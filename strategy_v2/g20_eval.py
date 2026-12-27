"""Full-board holdout replay and paired statistics for G20. No policy training."""
import sys
import numpy as np
from strategy_v2.g20_live import Player,seal,TEST,STUDY,CHOICE,METHODS
from strategy_v2.g20_data import *
def evaluate(tag):
    check(seal()==sha(TEST),"seal")
    details={};records=[];distinct=CONTROL[:-1]
    for key in CONTROL:
        d=load("hold",tag,key)
        n=len(d["side"]);ii=np.arange(n)
        goal,source,details[key]=verify("hold",tag,key,d)
        if key=="repeat":
            replay(primary,d,np.ones(n,bool))
            print(tag,"exact duplicate",n,flush=True)
            continue
        if key=="ppo":
            base=d
            check(not d["request"].any(),"control modified")
        if key=="pointer":primary=d
        prefix(base,d,24)
        same_first=d["action"][:,0]==0
        prefix(base,d,32,same_first)
        if key!="ppo":
            replay(base,d,same_first&(d["request"][:,1]==0))
            player=Player(key)
            for j,t in enumerate(TIMES):
                def hist(k):
                    v=TIMES[k]
                    return d["obs"][:,v-24:v-18],d["cmd"][:,v-5:v,0],d["tracks"][:,k]
                pred=player.choose(j,hist(j),hist(0),d["side"],d["action"][:,0] if j else np.zeros(n,int),d["active"][:,t])
                same(pred,d["request"][:,j],key+" readback")
        records.append(summarize(d,goal,source))
        print(tag,key,details[key],flush=True)
    data=rows("hold",tag)
    data.update({k:np.stack([r[k] for r in records],1) for k in records[0]})
    data.update(x=window(base,24),tracks=base["tracks"][:,0],
          later=window(primary,32),next_tracks=primary["tracks"][:,1],noise=np.full(n,int(tag=="noise")))
    target=OUT/"hold"/tag/"summary.npz"
    if target.exists():
        with np.load(target) as z:
            for k,v in data.items():same(v,z[k],k)
    else:np.savez_compressed(target,**data)
    put(target.with_suffix(".json"),dict(seal=sha(TEST),audit=details,raw={k:read(file("hold",tag,k).with_suffix(".json"))["raw"] for k in CONTROL},data=sha(target)))
def combined():
    parts=[]
    for tag in TAGS:
        path=OUT/"hold"/tag/"summary.npz";meta=read(path.with_suffix(".json"))
        check(meta["seal"]==sha(TEST) and meta["data"]==sha(path),"evidence")
        with np.load(path) as z:parts.append(dict(z))
    d=join(parts)
    with np.load(OUT/"paired.npz") as z:check(not set(d["board"])&set(z["board"]),"test overlap")
    return d
def metrics(d,mask):
    sel=d["valid"].all(1)&mask
    z={k:d[k][sel] for k in ("win","tie","risk","foul","changed","action","request")}
    return dict(planned=int(mask.sum()),n=int(sel.sum()),wins=z["win"].sum(0).tolist(),alerts=z["risk"].sum(0).tolist(),
         ties=z["tie"].sum(0).tolist(),events=z["foul"].sum(0).tolist(),
         changed=z["changed"].any(-1).sum(0).tolist(),requested=z["request"].any(-1).sum(0).tolist(),
         saved=(z["win"]&~z["win"][:,:1]).sum(0).tolist(),lost=(~z["win"]&z["win"][:,:1]).sum(0).tolist(),
         added=(z["risk"]&~z["risk"][:,:1]).sum(0).tolist(),cleared=(~z["risk"]&z["risk"][:,:1]).sum(0).tolist())
def intervals(d):
    n=read(TEST)["bootstrap"]
    rng=np.random.default_rng(20042)
    ok=d["valid"].all(1)
    y=np.column_stack([d[k][:,1:].astype(int)-d[k][:,:1] for k in ("win","risk")])
    y=np.column_stack((y*ok[:,None],ok))
    out=np.zeros((n,y.shape[1]))
    for noise in range(2):
        sel=d["noise"]==noise
        board,idx=np.unique(d["board"][sel],return_inverse=True)
        check(len(board)==SETS["hold"][-1] and (np.bincount(idx)==8).all(),"board schedule")
        totals=np.zeros((len(board),y.shape[1]));np.add.at(totals,idx,y[sel])
        rep=rng.integers(0,len(board),(n,len(board)))
        for k in range(y.shape[1]):out[:,k]+=totals[:,k][rep].sum(1)
    check((out[:,-1]>0).all(),"bootstrap uncovered")
    def one(j):
        return dict(net=int(y[:,j].sum()),pp=100.*y[:,j].sum()/ok.sum(),
             ci=np.percentile(100.*out[:,j]/out[:,-1],[2.5,97.5]).tolist())
    return {key:dict(win=one(j),alerts=one(j+3)) for j,key in enumerate(METHODS)}
def main():
    d=combined()
    masks=dict(all=np.ones(len(d["side"]),bool),red=d["side"]==0,white=d["side"]==1,fixed=d["noise"]==0,noise=d["noise"]==1)
    masks.update({k:d["role"]==j for j,k in enumerate(ROLES)})
    groups={k:metrics(d,v) for k,v in masks.items()}
    effects=intervals(d);p=effects["pointer"]
    passed=p["win"]["ci"][0]>0 and p["alerts"]["net"]<=0 and all(
        groups[k]["wins"][1]>groups[k]["wins"][0] for k in ("fixed","noise","red","white"))
    score=dict(seal=sha(TEST),order=list(CONTROL[:-1]),groups=groups,effects=effects,promote=bool(passed))
    put(OUT/"score.json",score)
    print(groups["all"],effects,passed)
if __name__=="__main__":
    for tag in sys.argv[1:]:evaluate(tag)
    main()
