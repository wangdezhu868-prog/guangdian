"""Verify the G5 protocol and all raw results. This module runs on CPU."""
from pathlib import Path
import numpy as np
from strategy_v2.g5_fit import OUT,ROOT,read,digest,save,load_policy
from strategy_v2.g5_option import FEATURES,eligible,START,STOP
from strategy_v2.g3_report import compare

RIVALS=["ppo","br2","br3","raid","buzzer"]
SHAPE=(2,5,24,2)


def need(value,reason):
    if not value:
        raise ValueError(reason)


def verify(base,items):
    for name,h in items.items():
        need(digest(base/name)==h,"Hash changed "+name)


def batch(path,seed,drseed,policy):
    d=read(path)
    n=int(np.prod(SHAPE))
    need(d["first_seed"]==seed and d["dr_seed"]==drseed and d["candidate_trackers"]==0,"Arena schedule")
    need(d["treatment_first"]==bool((seed%10000)//24%2),"Arm order")
    valid=np.asarray(d["valid"],bool)
    winners=np.asarray(d["winner"])
    events=np.asarray(d["gold_time"])
    touched=np.asarray(d["score"])>0
    board=np.where(touched.sum(1)==1,touched.argmax(1),-1)
    need(np.array_equal(valid,np.asarray(d["health"])==0),"Health")
    need(np.array_equal(board[valid],winners[valid]),"First-goal score")
    need(((events>=0.)&(events<=60.0001)).all() and np.array_equal((events>0)[valid],touched.any(1)[valid]),"Time")
    observed=np.asarray(d["live"],bool)
    times=np.array([START,34,40,53])[:,None]*.15
    need(np.array_equal(observed[:,valid],((events[None]>times+.0005)|(events[None]==0))[:,valid]),"Post-event decision")
    raw=np.asarray(d["x"],np.float32)
    need(raw.shape==(4,n,len(FEATURES)) and np.isfinite(raw).all() and not raw[~observed].any(),"Observations")
    elig=np.asarray(d["eligible"],bool)
    need(np.array_equal(elig,observed[0]&eligible(raw[0])),"Eligibility")
    value=np.ones(n) if policy is None else policy(raw[0])
    need(np.allclose(d["value"],value,atol=1e-8),"Action model")
    pushed=np.asarray(d["push_ticks"])
    need(np.array_equal(pushed>0,elig&(value>0)&(np.arange(n)>=n//2)),"Intervention")
    need(((pushed>=0)&(pushed<=STOP-START)).all(),"Commit duration")
    side=np.arange(n)%2
    p=np.where(winners<0,.5,(winners==side).astype(float))
    # The runner checked on-device sampled parameter equality before saving.
    # Raw files contain the RNG seeds, not the privileged parameter vectors.
    need(("dr" in path.name)==bool((seed//10000)%10),"Domain")
    return dict(keep=valid.reshape(SHAPE).all((0,-1)),p=p.reshape(SHAPE),time=events.reshape(SHAPE),
        boards=np.broadcast_to(seed+np.arange(24)[None,:,None],SHAPE[1:]),
        x=raw.reshape((4,*SHAPE,-1)).swapaxes(0,1),live=observed.reshape((4,*SHAPE)).swapaxes(0,1),
        eligible=elig.reshape(SHAPE),push=pushed.reshape(SHAPE),value=value.reshape(SHAPE),
        risk=np.asarray(d["risk"]).reshape((*SHAPE,3)),valid=int(valid.sum()),
        seconds=d["seconds"],torch=d["torch_reserved_mib"],warp=d["warp_high_mib"])


def stats(ds):
    def pair(key):
        return np.stack([d[key] for d in ds],axis=1)
    k=np.stack([d["keep"] for d in ds])
    p=pair("p")
    t=pair("time")
    risk=pair("risk")
    flags=risk.any(-1).astype(float)
    w=(p==1).astype(float)
    pushed=pair("push")
    rows=[]
    for i in (0,1):
        result=p[i][k]
        time=t[i][k]
        rows.append(dict(n=result.size,wins=int((result==1).sum()),losses=int((result==0).sum()),
             unresolved=int((result==.5).sum()),win_pct=round(float((result==1).mean()*100),3),
             timeouts=int((time==0).sum()),risky_games=int(flags[i][k].sum()),
             risk=risk[i][k].sum((0,1)).tolist(),eligible=int(pair("eligible")[i][k].sum()),
             committed=int((pushed[i][k]>0).sum()),
             wins_losses_by_s={str(tm):[int(((time<=tm)&(result==j)).sum()) for j in (1,0)]
                for tm in (3.9,5,5.1,6,6.3,7,7.95,8,10,15,30,60)}))
    return dict(ppo=rows[0],candidate=rows[1],wins=compare("wins",w[0],w[1],k),
             risk=compare("risky",flags[0],flags[1],k),points=compare("points",p[0],p[1],k))


def stage(name):
    base=OUT/name
    manifest=read(base/"manifest.json")
    train=name=="train"
    low,batches=(19300000,2) if train else (19400000,3)
    need(manifest["opponents"]==RIVALS and manifest["layouts"]==24 and manifest["features"]==list(FEATURES)
         and manifest["blocks"]==batches and manifest["first_seed"]==low and manifest["stage"]==name
         and manifest["snapshots"]==[26,34,40,53],"Schedule changed")
    verify(ROOT.parent,manifest["sha256"])
    policy=None
    if not train:
        model=read(OUT/"model.json")
        verify(ROOT,model["inputs"])
        policy=load_policy()
    items=[]
    hashes={"manifest.json":digest(base/"manifest.json")}
    for j in range(batches):
        for i,tag in enumerate(("standard","dr")):
            dest=base/f"{j}_{tag}.json"
            hashes[dest.name]=digest(dest)
            items.append(batch(dest,low+i*10000+j*24,low+17381+j,policy))
    nseeds=len(np.unique([r["boards"] for r in items]))
    need(nseeds==24*len(items),"Repeated layouts")
    result=dict(seeds=nseeds,valid=sum(t["valid"] for t in items),total=480*len(items),
        seconds=round(sum(r["seconds"] for r in items),2),torch_peak_mib=max(t["torch"] for t in items),
        warp_peak_mib=max(t["warp"] or 0. for t in items),hashes=hashes,pooled=stats(items),
        standard=stats(items[::2]),dr=stats(items[1::2]))
    return items,result


if __name__=="__main__":
    for name in ("train","confirm"):
        _,result=stage(name)
        save(OUT/name/"summary.json",result)
        print(name,result["valid"],result["pooled"])
