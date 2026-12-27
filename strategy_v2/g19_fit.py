"""Four board-level folds, G19. Train all alternatives before seeing new layouts."""
import sys
from pathlib import Path
import numpy as np
from strategy_v2.g19_live import OUT,TRAIN,CHOICE,SEAL,ROOT,METHODS,TIMES,read,put,sha,design,feed,flatten,best,infer,Planner,seal
from strategy_v2.g19_run import LOCK,TAGS,SEEDS,LAYOUTS
def arrays():
    p=OUT/"paired.npz"
    meta=read(OUT/"paired.json")
    assert sha(p)==meta["paired"] and meta["code"]==sha(ROOT/"g19_data.py")
    with np.load(p) as z:d=dict(z)
    n=len(d["side"]);ii=np.arange(n)
    blocks=[]
    score=np.stack((d["win"],d["risk"]),-1).astype("f")
    for a in range(-1,3):
        j=int(a!=-1)
        x=d["future"][:,a] if j else d["x"]
        parent=d["act"][:,a*3,0] if j else np.zeros(n,int)
        y=score[:,a*3:a*3+3] if j else score
        target=np.zeros_like(score)
        target[:,:y.shape[1]]=y-y[:,:1]
        mask=np.zeros(target.shape[:2],"f")
        mask[:,1:y.shape[1]]=1.
        direction=d["response"][:,a*3:a*3+3] if j else d["head"]
        blocks.append(dict(**feed(j,x,d["x"],d["side"],parent),dir=direction.astype(np.int64),
            live=d["late"][:,a] if j else d["live"],score=target,mask=mask,i=ii,stage=np.full(n,j)))
    return d,{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
def folds(d):
    # Separate physical/source strata, never split a board between train and evaluation.
    b=d["board"]
    group=np.empty(len(b),int)
    for k in np.unique(b//10000):
        m=b//10000==k
        group[m]=np.unique(b[m],return_inverse=True)[1]%4
    for j in range(4):
        test=group==j
        assert not set(b[test])&set(b[~test])
        yield ~test,test
    yield np.ones(len(b),bool),np.ones(len(b),bool)
def train():
    from strategy_v2.g8_fit import fitting
    assert read(TRAIN)==design()
    d,s=arrays()
    matrix=flatten({k:s[k] for k in ("x","early","meta")})
    for method in METHODS[2:]:
        q=np.zeros_like(s["score"])
        errors=[];files={}
        for f,(tr,va) in enumerate(folds(d)):
            for j in (0,1):
                valid=s["stage"]==j
                ids=valid&s["live"]&tr[s["i"]]
                test=valid&va[s["i"]]
                p,err=fitting(method,matrix[ids],s["score"][ids].reshape(int(ids.sum()),18))
                errors.append(err)
                if f==4:
                    file=OUT/(method+str(j)+".npz")
                    with file.open("xb") as t:np.savez_compressed(t,**p)
                    files[file.name]=sha(file)
                else:q[test]=infer([p,p],j,{k:s[k][test] for k in ("x","early","meta")})[0]
        cv=OUT/(method+"_cv.npz")
        np.savez_compressed(cv,value=q)
        put(OUT/(method+"_fit.json"),dict(study=sha(TRAIN),cv=sha(cv),weights=files,error=max(errors),data=sha(OUT/"paired.json")))
        print(method,errors,flush=True)
def selected(d,t,q):
    n=len(d["side"]);ii=np.arange(n)
    first,early=best(0,q[:n],t["x"][:n],t["live"][:n])
    idx=(1+first)*n+ii
    second,_=best(1,q[idx],t["x"][idx],t["live"][idx])
    final=first*3+second
    # If the round ends before t32, all second options share its unchanged terminal outcome.
    return early,final
def summary(d,act):
    i=np.arange(len(act))
    def delta(k):return d[k][i,act].astype(int)-d[k][:,0]
    a,b=delta("win"),delta("risk")
    return dict(wins=int(d["win"][i,act].sum()),flags=int(d["risk"][i,act].sum()),
        plus=int((a>0).sum()),minus=int((a<0).sum()),gain=int(a.sum()),warnings=int(b.sum()),
        by_domain=[int(a[d["noise"]==j].sum()) for j in (0,1)],
        by_source=[int(a[d["src"]==j].sum()) for j in (0,1)],
        requested=int(np.count_nonzero(act//3)+np.count_nonzero(act%3)),
        plans=np.bincount(act,minlength=9).tolist())
def choose():
    assert design()==read(TRAIN)
    d,t=arrays()
    record={};weights={}
    for method in METHODS:
        cv=OUT/(method+"_cv.npz")
        m=read(OUT/(method+"_fit.json"))
        assert m["cv"]==sha(cv) and m["data"]==sha(OUT/"paired.json") and m["study"]==sha(TRAIN)
        if method in METHODS[:2]:weights[method+".onnx"]=m["weights"]
        else:weights.update(m["weights"])
        with np.load(cv) as z:q=z["value"]
        assert q.shape==t["score"].shape and np.isfinite(q).all()
        a,b=selected(d,t,q)
        r=summary(d,b)
        record[method]=dict(closed=r,commit=summary(d,a),rechecked=int(((b!=a)&d["late"][np.arange(len(b)),b//3]).sum()),
           order=[r["gain"]-.75*max(0,r["warnings"]),-r["warnings"],-r["requested"]])
        print(method,r,flush=True)
    assert all(sha(OUT/name)==h for name,h in weights.items())
    choice=max(METHODS,key=lambda k:record[k]["order"])
    fixed={str(j):summary(d,np.full(len(d["side"]),j,int)) for j in range(9)}
    put(CHOICE,dict(choice=choice,study=sha(TRAIN),paired=sha(OUT/"paired.json"),weights=weights,cv=record,fixed=fixed))
    print("choice",choice)
def freeze():
    fit=read(CHOICE)
    d,t=arrays()
    plan=Planner()
    assert not set(d["board"])&{s+i for s in SEEDS for i in range(LAYOUTS)}
    for j in (0,1):
        sl=np.flatnonzero((t["stage"]==j)&t["live"])[:42]
        x=t["x"][sl];e=t["early"][sl]
        prev=np.maximum(t["meta"][sl,1:].argmax(1)-1,0)
        a=plan.choose(j,x[:,:,:28],x[:,:5,28:],t["meta"][sl,0],e[:,:,:28],e[:,:5,28:],prev,t["live"][sl])
        for i,r in enumerate(sl):
            b=plan.observe(TIMES[j],x[i,:,:28],x[i,:5,28:],t["meta"][r,0],active=True,early_request=20,
                initial=e[i,:,:28],initial_cmd=e[i,:5,28:],previous=prev[i])
            assert a[i]==b["recommend"]
    files={k:sha(ROOT/k) for k in ("g19_live.py","g19_gpu.py","g19_run.py","g19_eval.py","g19_data.py","g19_fit.py","g19_net.py")}
    record=dict(protocol=sha(LOCK),training=sha(CHOICE),choice=fit["choice"],files=files,
        weights=fit["weights"],seeds=list(SEEDS),n=8*LAYOUTS*2,bootstrap=16384,
        primary="Chosen two-stage feedback vs G18 on all 1536 paired gold starts. First single-team goal only. Simultaneous/no goal is not a win. Keep passes and no-ops.",
        additional="PPO vs candidate and G18, exposure, branch outcomes by domain, side, role and aggregate paired reaction diagnostic. Not primary.",
        gate="No invalid worlds, model replay bit-identical, lower paired 95% above 0 vs both G18 and PPO, no more flag games than either baseline, positive win delta both domains and colors vs either. No auto deployment.")
    put(SEAL,record)
    print("frozen",seal())
if __name__=="__main__":
    {"lock":lambda:put(TRAIN,design()),"tree":train,"choose":choose,"seal":freeze}[sys.argv[1]]()
