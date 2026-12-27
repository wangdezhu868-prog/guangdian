"""Next tracked locations under read, onset of close approach and 102s truth check."""
import numpy as np
from pathlib import Path
from strategy_v2.lanes_scout import label,MODEL,OUT,PLAN,plan,digest,read,save
from strategy_v2.lanes_live import Scout
from strategy_v2.watch_metric import auc,estimate
from strategy_v2.lanes_report import check
def confidence(board,mask,delta):
    # The score unit in estimate is percent, scale down so intervals are mm.
    x=(delta*mask).sum(1)*.01
    a=estimate(board,dict(n=mask.sum(1),all=mask.sum(1),delta=x))["delta"]
    return dict(mm=a["pp"],interval_mm=a["ci"])
def stat(x,boards,roles,p,q):
    future,near,mask=label(x)
    obs=x[:,:166]
    other=obs[:,:,2:4]*[3,1]
    me=obs[:,:,:2]*[3,1]
    gap=abs(me-other).max(-1)
    curr=np.repeat(other[:,:,None],3,axis=2)
    vel=obs[:,:,4:6]*.9
    times=np.arange(1,6,dtype=float)*.60
    rel=np.clip(other[:,:,None]+vel[:,:,None]*times[:,None],[.147,-.853],[2.853,.853])
    cv=rel[:,:,[0,1,4]]
    # The previous command is the only proxy for own intended velocity available here.
    ego=np.clip(me[:,:,None]+obs[:,:,None,7:9]*.65*times[:,None],[.147,-.853],[2.853,.853])
    swept=abs(ego-rel).max(-1).min(-1)
    error={k:np.linalg.norm(v.astype(float)-future,axis=-1)*1000 for k,v in (("net",p[:,:166]),("static",curr),("velocity",cv))}
    result={}
    for grp,keep in [("all",mask),("external",mask&(roles<8)[:,None]),("novel",mask&(roles>=10)[:,None]),
                  ("first20",mask&(obs[:,:,20]<20./120)),("last20",mask&(obs[:,:,20]>=82./120))]:
        n=int(keep.sum())
        test=keep&(gap>=.45)
        prob=q[:,:166][test]
        y=near[test]
        threshold=prob>=.5
        record=dict(n=n,rows=int(keep.any(1).sum()),median_mm={},mean_mm={},p90_mm={},approach=dict(
           n=int(y.size),events=int(y.sum()),auc_net=auc(prob,y),auc_gap=auc(-gap[test],y),auc_velocity=auc(-swept[test],y),
           brier=float(np.mean((prob-y)**2)),constant=float(y.mean()*(1.-y.mean())),calls=int(threshold.sum()),
           tp=int(y[threshold].sum()),recall=float(y[threshold].sum()/max(y.sum(),1)),
           precision=float(y[threshold].sum()/max(threshold.sum(),1))))
        for key,err in error.items():
            record["median_mm"][key]=np.median(err[keep],axis=0).tolist()
            record["mean_mm"][key]=err[keep].mean(0).tolist()
            record["p90_mm"][key]=np.percentile(err[keep],90,axis=0).tolist()
        record["paired_net_minus_velocity"]=[confidence(boards,keep,(error['net']-error['velocity'])[:,:,i]) for i in range(3)]
        result[grp]=record
    return result
def run(tags):
    assert read(PLAN)==plan()
    m=read(MODEL/"scout.json")
    assert m["plan"]==digest(PLAN)
    sess=Scout(MODEL).net
    arr=[]
    refs={}
    for key in tags:
        d,meta=check(key,full=False)
        refs[key]=meta
        keep=d["valid"][:,0]
        arr.append(tuple(d[k][keep] for k in ("x","board","role","trajectory","weight","paths")))
        del d
    x,b,r,tr,w,paths=[np.concatenate(t) for t in zip(*arr)]
    assert not set(b)&set(sum(read(MODEL/"manifest.json")["boards"],[]))
    p,q=[np.concatenate(k) for k in zip(*(sess.run(["xy","near"],dict(x=a,h=np.zeros((1,len(a),40),np.float32)))
                                   for a in np.array_split(x,max(len(x)//96,1))))]
    report=stat(x,b,r,p,q)
    # Fresh read episodes only. Both networks see the same 102s history.
    keep=(r<8)&(x[:,-1,6]>.5)
    y=tr[keep,0,:2,:2]
    avg=(w[keep,0,:,None,None]*paths[keep,0]).sum(1)
    report["on_truth"]={"n":len(y)}
    for k,v in (("scout",p[keep,-1,1:]),("mixture",avg),("static",x[keep,-1,None,2:4]*[3.,1.])):
        report["on_truth"][k]=np.linalg.norm(v-y,axis=-1).mean(0).tolist()
    report.update(script=digest(Path(__file__)),model=digest(MODEL/"scout.json"),sources=refs)
    print(report["external"]["mean_mm"],report["external"]["approach"],report["on_truth"])
    save(OUT/("scout.json" if len(tags)>1 else tags[0]+"_scout.json"),report)
if __name__=="__main__":
    import sys
    run(sys.argv[1:] or ["fast","var"])
