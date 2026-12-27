"""Independent CPU gold replay accounting and paired diagnostics.

This audit never invokes the simulator. Untriggered subsets are descriptive
comparisons, not randomized interventions on option termination.
"""
import numpy as np
from strategy_v2.g4_lane import NAMES
from strategy_v2.g4_report import OUT,ROOT,load,digest,save,choose
from strategy_v2.g3_report import compare


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(stage,tag,used,sel):
    folder=OUT/stage
    m=load(folder/"manifest.json")
    for key,h in m["sha256"].items():
        need(digest(ROOT.parent/key)==h,key)
    need(m["criterion"]==sel["criterion"],"Selection changed")
    arms=list(NAMES) if stage=="dev" else ["ppo","lane",sel["winner"]]
    need(m["arms"]==arms and m["opponents"]==["ppo","br2","br3","raid","buzzer"],"Schedule")
    start=m["seeds"][int(tag=="dr")]
    boards=set(range(start,start+m["layouts"]))
    need(not (boards & used),"Repeated seed")
    used.update(boards)
    d=load(folder/(tag+".json"))
    shape=(len(arms),len(m["opponents"]),m["layouts"],2)
    n=int(np.prod(shape))
    dr=np.asarray(d["dr_params"])
    need(d["candidate_trackers"]==0 and dr.shape==(m["layouts"],6) and np.isfinite(dr).all(),"Domain")
    need((np.unique(dr,axis=0).shape[0]>1)==(tag=="dr"),"DR off or identical")
    valid=np.array(d["valid"],bool)
    need(np.array_equal(valid,np.array(d["health"])==0),"Validity mismatch")
    score=np.asarray(d["score"])
    side=np.arange(n)%2
    event=np.asarray(d["gold_time"])
    own=score[np.arange(n),side]>0
    other=score[np.arange(n),1-side]>0
    w=np.where(own==other,-1,np.where(own,side,1-side))
    need(np.array_equal(w[valid],np.asarray(d["winner"])[valid]),"Score mismatch")
    need(((event>=0.)&(event<=60.0001)).all() and ((event>0)==(own|other))[valid].all(),"Time")
    outcome=np.where(own==other,0,np.where(own,1,-1))
    def log(k):
        return np.asarray(d[k]).reshape(len(arms)-1,*shape[1:])
    ticks,exit_type,push,phase=(log(k) for k in ("exit_tick","exit_type","push_ticks","max_phase"))
    need(np.array_equal(ticks>=0,exit_type>0),"Release missing")
    need((ticks<=52).all() and np.isin(exit_type,[0,1,2]).all(),"Release code")
    need(np.array_equal(push>0,phase==3) and (phase<=3).all() and (phase>=0).all(),"Push phase")
    need((exit_type[0]!=2).all(),"G3 released by G4")
    for name,t in (("entry",0),("push45",3),("push90",6),("push150",10),("short_align",8)):
        if name in arms:
            need((push[arms.index(name)-1]<=t).all(),"Push budget")
    keep=valid.reshape(shape).all(axis=(0,3))
    return dict(keep=keep,outcome=outcome.reshape(shape),time=event.reshape(shape),
                risk=np.asarray(d["risk"]).reshape(*shape,3),
                ticks=ticks,exit_type=exit_type,push=push,phase=phase,
                seconds=float(d["seconds"]),valid=int(valid.sum()),total=n)


def detail(records,arms,summary):
    for key,h in summary["hashes"].items():
        need(digest(ROOT/key)==h,"Raw data changed "+key)
    keep=np.stack([r["keep"] for r in records])
    data={k:np.stack([r[k] for r in records],axis=1) for k in ("outcome","time","risk","ticks","exit_type","push","phase")}
    wins=(data["outcome"]==1).astype(float)
    risk=data["risk"].any(-1).astype(float)
    out=dict(seconds=round(sum(r["seconds"] for r in records),1),
             valid=sum(r["valid"] for r in records),total=sum(r["total"] for r in records),
             common_per_arm=2*int(keep.sum()),arms={})
    for i,name in enumerate(arms):
        o=data["outcome"][i][keep]
        t=data["time"][i][keep]
        row=summary["pooled"][name]
        for k,v in (("wins",o==1),("losses",o==-1),("unresolved",o==0),("risky_games",risk[i][keep])):
            need(int(v.sum())==row[k],"Win or risk mismatch "+name)
        need(data["risk"][i][keep].sum((0,1)).tolist()==row["risk"],"Risk total")
        for s,c in row["times"].items():
            need([int(((o==k)&(t<=float(s))).sum()) for k in (1,-1)]==c,"Time split")
        result=out["arms"][name]=dict(timeouts=int((t==0).sum()),simultaneous=int(((t>0)&(o==0)).sum()))
        # Fixed landmarks. Always count paired cases from the full sample.
        windows=result["time_windows"]={}
        for lo,hi in ((0,5),(5,6),(6,8),(8,60)):
            in_window=(data["time"]>lo)&(data["time"]<=hi)
            cell=windows[f"{lo}-{hi}"]={}
            for key,code in (("wins",1),("losses",-1)):
                indicators=(in_window&(data["outcome"]==code)).astype(float)
                cell[key]=int(indicators[i][keep].sum())
                if i and len(arms)==3:
                    cell[key+"_vs_ppo"]=compare(key,indicators[0],indicators[i],keep)
        for key in ("wins","losses"):
            need(sum(v[key] for v in windows.values())==row[key],"Window sum")
        if i==0:
            continue
        ix=i-1
        early=data["exit_type"][ix][keep]==2
        ticks=data["ticks"][ix][keep]
        phase=data["phase"][ix][keep]
        pushed=data["push"][ix][keep]
        result.update(initiated=int((phase>0).sum()),push_games=int((phase==3).sum()),
                      early_exit=int(early.sum()),natural_exit=int(((ticks>=0)&~early).sum()),
                      median_any_exit_s=round(.15*float(np.median(ticks[ticks>=0])),3) if (ticks>=0).any() else None,
                      median_early_exit_s=round(.15*float(np.median(ticks[early])),3) if early.any() else None,
                      median_push_s=round(.15*float(np.median(pushed)),3))
        if i>1 and name=="progress":
            g3=data["outcome"][1][keep]
            t0=data["time"][1][keep]
            # This split conditions on one arm's post-treatment observations.
            for label,k in (("no_extra_exit",~early),("extra_exit",early)):
                result[label]=dict(n=int(k.sum()),result_different=int(((o!=g3)&k).sum()),
                    time_different=int(((t!=t0)&k).sum()),g3_wins=int(((g3==1)&k).sum()),
                    g4_wins=int(((o==1)&k).sum()))
        if len(arms)==3:
            result["risky_vs_ppo"]=compare("risk",risk[0],risk[i],keep)
            result["by_opponent"]={}
            for j,rival in enumerate(("ppo","br2","br3","raid","buzzer")):
                k=keep[:,j:j+1]
                result["by_opponent"][rival]=compare("wins",wins[0,:,j:j+1],wins[i,:,j:j+1],k)
            result["by_color"]={}
            for c,color in enumerate(("red","white")):
                result["by_color"][color]=dict(ppo=int(wins[0][keep][:,c].sum()),
                     candidate=int(wins[i][keep][:,c].sum()),n=int(keep.sum()))
    return out


def audit():
    sel=load(OUT/"selection.json")
    for key,h in sel["hashes"].items():
        need(digest(ROOT/key)==h,"Changed selection "+key)
    need(choose(load(OUT/"dev"/"summary.json")["pooled"])==sel["winner"],"Selection error")
    summary=dict(selected=sel["winner"],notes=[
        "Each case uses the absolute winning side from the first-event board. Both colors and all arms must pass health checks.",
        "The trigger split uses post-treatment events, so differences do not estimate causal effects. No-extra-exit drift is diagnostic only.",
        "Opponent, time and color analyses are exploratory. The prespecified primary comparison pools both fixed confirmation blocks."
    ])
    used=set()
    joint=[]
    for stage in ("dev","confirm","extra"):
        records=[read(stage,tag,used,sel) for tag in ("standard","dr")]
        arms=load(OUT/stage/"manifest.json")["arms"]
        summary[stage]=detail(records,arms,load(OUT/stage/"summary.json"))
        if stage!="dev":
            joint.extend(records)
    summary["combined"]=detail(joint,arms,load(OUT/"combined.json"))
    summary["distinct_layout_seeds"]=len(used)
    summary["total"]=sum(summary[k]["total"] for k in ("dev","combined"))
    summary["valid"]=sum(summary[k]["valid"] for k in ("dev","combined"))
    summary["seconds"]=round(sum(summary[k]["seconds"] for k in ("dev","combined")),1)
    save(OUT/"audit.json",summary)
    print("valid",summary["valid"],"total",summary["total"],"layouts",len(used))
    print(summary["combined"]["arms"][sel["winner"]])


if __name__=="__main__":
    audit()
