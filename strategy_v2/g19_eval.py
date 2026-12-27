"""Frozen holdout integrity, single-car input parity and paired outcomes."""
import sys
import numpy as np
from strategy_v2.g19_data import (verify,prefix,replay,inputs,targets,join,rows,load,archive,eq,
                  ROOT,OUT,LOCK,TAGS,TIMES,check,read,sha,put)
from strategy_v2.g19_live import (Planner,CHOICE,SEAL,seal,infer,best,feed)
from strategy_v2.g19_run import LAYOUTS,SEEDS
KEYS=("ppo","00","model","repeat")

def collection(tag):
    study=seal()
    group={};proof={}
    for key in KEYS:
        d=load(tag,key,False)
        info=read(archive(tag,key,False).with_suffix(".json"))
        check(info["test"]==study,"unregistered test run")
        verify(d,tag,key,False)
        group[key]=d
        proof[key]=info
    z,a,b,c=(group[k] for k in KEYS)
    n=len(a["side"]);ii=np.arange(n);side=a["side"]
    for v in (a,b,c):
        for start in (0,20,24):
            mask=v["route"]==start
            if not start:replay(z,v,mask,False)
            else:prefix(z,v,start,mask)
    eq(b["request"],c["request"],"repeat decisions")
    replay(b,c,np.ones(n,bool))
    for k in ("route","offered","expected","response","state"):eq(a[k],b[k],"G18 history "+k)
    prefix(a,b,24)
    same=b["action"][:,0]==0
    prefix(a,b,32,same)
    replay(a,b,same&(b["action"][:,1]==0))
    check(not z["request"].any() and not a["request"].any(),"control request")
    model=Planner()
    first=inputs(b,24)
    end=inputs(b,32)
    changed=np.stack([((b["native"][:,j]!=b["cmd"][:,t:t+4,0]).any(2)&b["active"][:,t:t+4]).sum(1) for j,t in enumerate(TIMES)],1)
    valid=(b["route"]==20)
    comparison=[]
    for j,t in enumerate(TIMES):
        x=(first,end)[j]
        prev=b["action"][:,0] if j else np.zeros(n,int)
        live=valid&b["active"][:,t]
        args=feed(j,x,first,side,prev)
        q=infer(model.engine,j,args)[0]
        decision,route=best(j,q,x,live)
        eq(decision,b["request"][:,j],"CPU response path")
        for i in np.flatnonzero(live):
            r=model.observe(t,x[i,:,:28],x[i,:5,28:],int(side[i]),active=True,early_request=20,
                     initial=first[i,:,:28],initial_cmd=first[i,:5,28:],previous=int(prev[i]))
            check(r["recommend"]==decision[i],"single policy mismatch")
        _,p,h=infer(model.mind,j,args)
        focus=live&(b["action"][:,j]!=0)
        if j:focus&=same
        alt=decision
        comparison.append(dict(focus=focus,base=targets(a,t),path=targets(b,t),
            original=p[:,0],after=p[ii,alt],change=h[ii,alt],proposal=route))
    def stacked(k):return np.stack([v[k] for v in comparison],1)
    def arm(k):return np.stack([v[k] for v in (z,a,b)],1)
    result=dict(board=b["board"],role=b["role"],side=side,noise=np.full(n,int(tag=="noise")),route=b["route"],
         win=arm("winner")==side[:,None],ties=arm("winner")==-1,score=arm("score"),gold_time=arm("gold_time"),
         foul=arm("foul_counts")[ii,:,side],action=b["action"],request=b["request"],changed=changed,
         raw=arm("winner"),first=first,end=end,end_live=b["active"][:,32],first_live=b["active"][:,24],
         **{k:stacked(k) for k in comparison[0]})
    result["risk"]=(result["foul"]>0).any(-1)
    path=OUT/"test"/tag/"results.npz"
    if path.exists():
        with np.load(path) as data:
            for k,v in result.items():eq(v,data[k],"summary changed "+k)
    else:np.savez_compressed(path,**result)
    put(path.with_suffix(".json"),dict(proof=proof,data=sha(path),model=study))
    print(tag,n,len(np.unique(b["board"])),result["win"].sum(0),result["risk"].sum(0),flush=True)
def statistics(d,mask):
    ix=np.flatnonzero(mask)
    win=d["win"][ix].astype(int)
    warn=d["risk"][ix].astype(int)
    return dict(n=len(ix),wins=win.sum(0).tolist(),flags=warn.sum(0).tolist(),ties=d["ties"][ix].sum(0).tolist(),
                rescue=[int((win[:,2]>win[:,j]).sum()) for j in (0,1)],
                lost=[int((win[:,2]<win[:,j]).sum()) for j in (0,1)],
                new=[int((warn[:,2]>warn[:,j]).sum()) for j in (0,1)],
                cleared=[int((warn[:,2]<warn[:,j]).sum()) for j in (0,1)])
def intervals(d):
    values=[]
    for name in ("win","risk"):
        y=d[name].astype(int)
        values.extend([y[:,2]-y[:,1],y[:,2]-y[:,0],y[:,1]-y[:,0]])
    rng=np.random.default_rng(19041)
    samples=np.zeros((16384,len(values)))
    for j in (0,1):
        use=d["noise"]==j
        b,idx=np.unique(d["board"][use],return_inverse=True)
        check(len(b)==LAYOUTS and (np.bincount(idx)==8).all(),"unpaired")
        picks=rng.integers(0,len(b),(len(samples),len(b)))
        for l,v in enumerate(values):
            samples[:,l]+=np.bincount(idx,weights=v[use])[picks].sum(1)
    count=len(d["win"])
    result={}
    for i,k in enumerate(("win_g18","win_ppo","g18_ppo","risk_g18","risk_ppo","g18_risk_ppo")):
        result[k]=dict(net=int(values[i].sum()),pp=100.*values[i].mean(),
            ci=np.percentile(100*samples[:,i]/count,[2.5,97.5]).tolist())
    return result
def accuracy(d,focus):
    if not focus.any():return dict(n=0)
    x,y=d["base"][focus],d["path"][focus]
    p,h=d["original"][focus],d["after"][focus]
    c=d["change"][focus]
    v=(x!=y)&(x!=5)&(y!=5)
    avg=lambda z:z.mean(0).tolist()
    return dict(n=len(v),original=avg(p.argmax(-1)==x),after=avg(h.argmax(-1)==y),actual=avg(v),forecast=avg(c),
               brier=avg((v-c)**2),alive=avg((x!=5)&(y!=5)))
def main():
    files={};parts=[]
    for tag in TAGS:
        file=OUT/"test"/tag/"results.npz"
        info=read(file.with_suffix(".json"))
        check(sha(file)==info["data"] and info["model"]==sha(SEAL),"changed evidence")
        files[tag]=sha(file)
        with np.load(file) as z:parts.append(dict(z))
    d=join(parts);n=len(d["win"])
    assert n==16*LAYOUTS and not set(d["board"]).intersection(np.load(OUT/"paired.npz")["board"])
    scopes=dict(all=np.ones(n,bool),first=d["route"]==20,late=d["route"]==24,passive=d["route"]==0,
              changes=d["changed"].any(1),requests=d["request"].any(1),actual=d["action"].any(1),
              fixed=d["noise"]==0,noise=d["noise"]==1,red=d["side"]==0,white=d["side"]==1)
    scopes.update({"role"+str(i):d["role"]==i for i in range(4)})
    results={k:statistics(d,m) for k,m in scopes.items()}
    effects=intervals(d)
    accept=all(effects["win_"+k]["ci"][0]>0 and effects["risk_"+k]["net"]<=0 for k in ("ppo","g18"))
    for k in ("fixed","noise","red","white"):
        accept&=results[k]["wins"][2]>max(results[k]["wins"][:2])
    checked=(d["route"]==20)&d["first_live"]&d["end_live"]
    changed=checked&(d["proposal"][:,0]%3!=d["request"][:,1])
    forecast={str(t):accuracy(d,d["focus"]&(np.arange(2)[None,:]==j)) for j,t in enumerate(TIMES)}
    result=dict(setup=sha(SEAL),source=sha(Path(__file__)),method=read(CHOICE)["choice"],evidence=files,
         primary=results["all"],groups=results,effects=effects,promote=bool(accept),opponent=forecast,
         rechecks=int(checked.sum()),changed=int(changed.sum()),nominal=np.bincount(d["request"][:,0]*3+d["request"][:,1],minlength=9).tolist(),
         actual=np.bincount(d["action"][:,0]*3+d["action"][:,1],minlength=9).tolist())
    put(OUT/"score.json",result)
    print(results["all"],effects,accept)
if __name__=="__main__":
    for tag in sys.argv[1:]:collection(tag)
    main()
