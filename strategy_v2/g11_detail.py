"""Supplementary matched domain transfer and point-in-time behavioral analyses."""
from pathlib import Path
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,FT,N,SEEDS,digest,save,read,checked
from strategy_v2.g11_report import verify,evaluation,decisions,compare
from strategy_v2.g11_policy import route,Sensors,RISK
from strategy_v2.g11_data import batches,readings
from strategy_v2.g11_adapt import transfer
from strategy_v2.g9_data import commands
from strategy_v2.g10_report import scores,paired_gain


def stats(d,z,act,ref=0):
    ids=np.flatnonzero(z&d["keep"])
    if not len(ids):
        return None
    before=d["win"][ids,ref]
    after=d["win"][ids,act[ids]]
    fw,tw=d["risk"][ids,ref],d["risk"][ids,act[ids]]
    return dict(n=len(ids),wins=[int(before.sum()),int(after.sum())],risk=[int(fw.sum()),int(tw.sum())],
             delta=paired_gain(after-before,d["board"][ids],d["domain"][ids]))


def trace():
    telemetry=[]
    for name in SEEDS:
        with np.load(OUT/(name+".npz")) as z:
            elapsed=z["gold_time"]
            cmd=z["cmd"]
            live=z["active"]
            bins=commands(cmd[:,:,:,1],np.arange(N)%2)
            telemetry.append((elapsed,cmd,live,bins))
    return [np.concatenate([v[j] for v in telemetry],1) for j in range(4)]


def investigate(d,base):
    with np.load(OUT/"sensors.npz") as f:
        obs=dict(f)
    times,cmd,live,behavior=trace()
    a=base["action"]
    idx=np.arange(len(a))
    valid=d["keep"]
    sources=readings(d)
    report={}
    for j,t in enumerate((20,24)):
        arm=2+j
        options=np.full(len(idx),arm)
        test=(valid&d["active"][:,j])
        choose=a==arm
        request=choose&test
        if j:
            test&=a!=2
        truth=obs["target"][:,j,0]
        hold=base["held"][:,j]
        seen=obs["seen"][:,j]
        side=obs["side_p"][:,j]
        high=obs["dist"][:,j,1:4].sum(1)>=.5
        same=(side>=.5)==(d["hist"][:,j,-1,20]>=0)
        point=FT+4*j
        k=point+4
        changed=np.linalg.norm(cmd[arm,:,point,0]-cmd[0,:,point,0],axis=-1)>.05
        both=live[0,:,k]&live[arm,:,k]
        rchanged=both&(behavior[arm,:,k]!=behavior[0,:,k])
        repeat=both&live[1,:,k]&(behavior[0,:,k]!=behavior[1,:,k])
        y=report[str(t)]=dict(forced={},selected={},legal=int((test&base["legal"][:,j]).sum()),
            changed_first=int((request&changed).sum()),changed_rival=int((request&rchanged).sum()),
            paired_alive=int((request&both).sum()),repeat_changed=int((request&repeat).sum()),
            estimated_utility_sum=float(base["adv"][request,j].sum()),
            realized_utility_vs_replays=float(((d["win"][request,arm]-d["win"][request,:2].mean(1))-
                RISK*(d["risk"][request,arm]-d["risk"][request,:2].mean(1))).sum()))
        for label,z in (("all",test),("predicted_own",hold),("predicted_free",~hold),("actual_own",truth),
                         ("false_negative",truth&~hold),("actual_free",~truth),
                         ("pressure",sources[:,j,-1].any(1)),("no_pressure",~sources[:,j,-1].any(1)),
                         ("near_rival_new",seen&high&same),("far_rival_new",seen&high&~same),
                         ("no_rival_new",~high),("camera_rival",seen),("rival_missing",~seen),("motion_changed",changed),
                         ("motion_similar",~changed),("main",d["domain"]==0),("dr",d["domain"]==1)):
            y["forced"][label]=stats(d,test&z,options)
            y["selected"][label]=stats(d,request&z,options)
    report["wins_by_time"]={}
    for key,z in (("ppo",np.zeros_like(a)),("fused",a)):
        clock=times[z,idx]
        w=d["win"][idx,z].astype(bool)&valid
        report["wins_by_time"][key]={str(t):int(((clock>0)&(clock<=t)&w).sum()) for t in (5,6,8,12,20,60)}
    return report


def shifted(d,base):
    rows={}
    for name,cfg in [("on_02",dict(on=.02)),("on_20",dict(on=.20)),("zero_delay",dict(delay=0)),
                     ("miss_20",dict(miss=.20)),("miss_false",dict(miss=.20,spurious=.03)),("stuck_low",dict(scale=0.))]:
        a=decisions(d,"fused",readings(d,**cfg))["action"]
        rows[name]=dict(requested=int((a>0).sum()),differences=int((a!=base["action"]).sum()),
                wins=int(d["win"][np.arange(len(a)),a].sum()))
    return rows


def extras(d,base):
    h=read(OUT/"adapt_models.json")
    checked(h["prior"]==digest(OUT/"report.json") and h["training"]==digest(OUT/"fit.json"),"Wrong model set")
    for k,v in h["models"].items():
        checked(v["sha256"]==digest(OUT/(k+".npz")),"Bad specialist")
    stages=batches(d,Sensors(),"fused")
    out={}
    for j,t in enumerate((20,24)):
        vals=transfer(d["hist"][:,j],stages[j][0],t)
        for k,v in vals.items():
            out.setdefault(k,[]).append(v)
    z={k:np.column_stack(v) for k,v in out.items()}
    result={"discriminator":[scores(d["domain"]>0,p,.5) for p in z.pop("score").T]}
    for name,q in z.items():
        a=route(q,base["legal"],base["held"])
        result[name]=compare(d,a)
        print(name,result[name]["actions"],result[name]["wins"],result[name]["risk"],result[name]["primary"])
    return result


if __name__=="__main__":
    verify()
    data,_=evaluation()
    base=decisions(data,"fused")
    out=dict(frozen=digest(OUT/"report.json"),source=digest(Path(__file__)),models=digest(OUT/"adapt_models.json"),
            observations=investigate(data,base),sensor=shifted(data,base),exploration=extras(data,base))
    save(OUT/"detail.json",out)
