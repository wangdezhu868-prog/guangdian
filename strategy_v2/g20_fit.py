"""Freeze G20 before held-out simulation. Board-level splits and OOF action thresholds."""
import sys
from strategy_v2.g20_live import *
from strategy_v2.g20_run import SETS,TAGS
THRESHOLDS=(0.,.025,.075)
def study():
    return dict(data=sha(OUT/"paired.json"),schedule=sha(PLAN),methods=list(METHODS),
       code={k:sha(ROOT/(k+".py")) for k in ("g20_fit","g20_live","g20_data","g20_net","g8_fit","g7_fit","g8_live")},
       seeds=[2021,2027,2039],epochs=22,batch=192,folds=4,thresholds=list(THRESHOLDS),
       rule="Within each method select one threshold by closed-loop board OOF win gain minus .75 positive additional flag games. Ties prefer fewer flag games then fewer changed commands then higher threshold. No test-based selection. Pointer is primary regardless of training.",
       pointer="Shared entity encoder and Deep Sets pool. Query-key dot attention over locally tracked pieces and three additional slots. GRU over six pre-command frames. Auxiliary targets include current and conditional rival target distribution, rival directions and paired responses. Plain control ignores auxiliary losses and response readouts. No opposing metadata as input.")
def folds(d):
    board=d["board"];g=board%4
    for f in range(4):
        val=g==f
        check(not set(board[val])&set(board[~val]),"overlap")
        yield ~val,val
    yield np.ones(len(g),bool),np.ones(len(g),bool)
def labels(goal,source,valid):
    # If two local tracks share a detection ancestry, credit probability mass on either.
    ok=(goal[...,None]==source[:,None,:])&(goal[...,None]>=0)&(valid[:,None,:]>.5)
    missing=(goal>=0)&~ok.any(-1)
    correct=np.concatenate((ok,np.stack((missing,goal==-1,goal==-3),-1)),-1)
    check(np.array_equal(correct.any(-1),goal!=-2),"invalid target")
    return correct.astype("f")
def raw(d,a):
    # a=-1 is first step, otherwise the second step after that exact first action.
    j=int(a>=0);n=len(d["board"]);idx=np.arange(n)
    key=a*3 if j else 0
    ids=np.arange(3)*(1 if j else 3)+key
    t=TIMES[j]
    u=d["target"][:,ids]
    initial=u[:,0,t]
    future=u[:,:,[t+4,t+8]]
    direct=d["command"][:,ids,j]
    skills=d["skills"][:,ids][:,:,[t+4,t+8]]
    move=d["sidestep"][:,ids][:,:,[t+4,t+8]]
    paired=(future[:,1:]>=0)&(future[:,:1]>=0)
    both=(future[:,1:]!=-3)&(future[:,:1]!=-3)
    changed=(future[:,1:]!=future[:,:1])&paired
    category=(skills[:,1:]!=skills[:,:1])&both
    turn=(direct[:,1:]!=direct[:,:1])&both
    dodge=(move[:,1:]!=move[:,:1])&both
    reaction=np.stack((changed,category,turn,dodge),-1).astype("f")
    first=d["x"]
    x=d["future"][:,a] if j else first
    tr=d["next_tracks"][:,a] if j else d["tracks"]
    parent=d["action"][:,key,0] if j else np.zeros(n,int)
    features=args(j,x,first,d["side"],parent,tr)
    tag=labels(np.column_stack((initial,future.reshape(n,-1))),d["source"][:,key,j],features["valid"])
    outcomes=np.stack((d["win"],d["risk"]),-1).astype("f")
    q=np.zeros_like(outcomes)
    y=outcomes[:,key:key+(3 if j else 9)]
    q[:,:y.shape[1]]=y-y[:,:1]
    mask=np.zeros((n,9),"f")
    mask[:,1:y.shape[1]]=1.
    return dict(**features,labels=tag,heads=direct.astype(np.int64),change=reaction,target=q,mask=mask,
        live=d["live"][:,key,j]&d["valid"].all(1),idx=idx,stage=np.full(n,j))
def arrays():
    path=OUT/"paired.npz"
    info=read(path.with_suffix(".json"))
    check(sha(path)==info["data"] and info["source"]==sha(ROOT/"g20_data.py"),"training data")
    with np.load(path) as z:d=dict(z)
    packs=[raw(d,j) for j in range(-1,3)]
    return d,{k:np.concatenate([v[k] for v in packs]) for k in packs[0]}
def forest():
    from strategy_v2.g8_fit import fitting
    check(study()==read(STUDY),"training lock")
    d,z=arrays();x=matrix(z);y=z["target"].reshape(len(x),18)
    pred=np.zeros_like(y)
    errors=[];files={}
    for f,(tr,va) in enumerate(folds(d)):
        for j in (0,1):
            use=z["stage"]==j
            train=use&z["live"]&tr[z["idx"]];test=use&va[z["idx"]]
            p,e=fitting("forest",x[train],y[train])
            errors.append(float(e))
            if f<4:pred[test]=predict(x[test],p)
            else:
                path=OUT/("forest"+str(j)+".npz")
                with path.open("xb") as h:np.savez_compressed(h,**p)
                files[path.name]=sha(path)
    dest=OUT/"forest_cv.npz"
    with dest.open("xb") as h:np.savez_compressed(h,value=pred.reshape(-1,9,2))
    put(OUT/"forest_fit.json",dict(weights=files,study=sha(STUDY),cv=sha(dest),error=max(errors)))
def routes(d,z,q,thr):
    n=len(d["board"]);i=np.arange(n)
    first,pre=select(0,q[:n],z["x"][:n],z["live"][:n],thr)
    parent=i+(1+first)*n
    sec,_=select(1,q[parent],z["x"][parent],z["live"][parent],thr)
    return first*3+sec,pre
def result(d,opt):
    i=np.flatnonzero(d["valid"].all(1))
    def diff(k):
        a=d[k][i,opt[i]].astype(int);b=d[k][i,0].astype(int)
        return int(a.sum()),int((a-b).sum())
    wins,net=diff("win");flags,warning=diff("risk")
    changed=int(d["changed"][i,opt[i]].any(1).sum())
    return dict(n=len(i),wins=wins,gain=net,alerts=flags,added=warning,changed=changed,
            order=[net-.75*max(0,warning),-flags,-changed])
def choose():
    check(read(STUDY)==study(),"study")
    d,z=arrays();methods={};weights={}
    for method in METHODS:
        meta=read(OUT/(method+"_fit.json"))
        cv=OUT/(method+"_cv.npz")
        check(meta["study"]==sha(STUDY) and meta["cv"]==sha(cv),"model provenance")
        weights.update(meta["weights"])
        with np.load(cv) as r:q=r["value"]
        records=[]
        for t in THRESHOLDS:
            y,pre=routes(d,z,q,t)
            records.append(dict(threshold=t,closed=result(d,y),commit=result(d,pre)))
        winner=max(records,key=lambda r:r["closed"]["order"]+[r["threshold"]])
        methods[method]=dict(threshold=winner["threshold"],cv=records)
        print(method,winner,flush=True)
    for k,h in weights.items():check(sha(OUT/k)==h,k)
    put(CHOICE,dict(study=sha(STUDY),weights=weights,methods=methods,base=result(d,np.zeros(len(d["board"]),int))))
def freeze():
    check(read(STUDY)==study(),"study")
    d,z=arrays()
    for method in METHODS:
        player=Player(method)
        for j in (0,1):
            ix=np.flatnonzero((z["stage"]==j)&z["live"])[:48]
            views={k:z[k][ix] for k in XKEY}
            batch=run(player.engine,j,views)
            for i in range(len(ix)):
                single=run(player.engine,j,{k:v[i:i+1] for k,v in views.items()})
                for k,v in batch.items():np.testing.assert_allclose(single[k],v[i:i+1],atol=.00001,rtol=.00001)
    for seed in SETS["hold"][:2]:check(not set(d["board"])&set(range(seed,seed+SETS["hold"][2])),"reused")
    code={k+".py":sha(ROOT/(k+".py")) for k in ("g20_eval","g20_fit","g20_gpu","g20_run","g20_proof","g20_data","g20_live","g20_net")}
    put(TEST,dict(schedule=sha(PLAN),choice=sha(CHOICE),code=code,method="pointer",bootstrap=16384,
        gate=read(PLAN)["metrics"]))
    print("sealed",seal())
if __name__=="__main__":
    {"lock":lambda:put(STUDY,study()),"tree":forest,"choose":choose,"seal":freeze}[sys.argv[1]]()
