"""Freeze and independently check the same-state CUDA experiment on the CPU."""
import argparse
import numpy as np
from strategy_v2.g5_option import START,STOP,FEATURES
from strategy_v2.g6_data import ROOT,OUT,ARCH,read,save,digest,checked
from strategy_v2.g6_live import PATH,params
from strategy_v2.g6_route import LIMIT,recommendation
from strategy_v2.g3_report import compare

TRIAL=OUT/"trial"
SEEDS={"standard":19600000,"dr":19610000}
DR=19617381
RIVALS_=["ppo","br2","br3","raid","buzzer"]
ARMS=("ppo","gate","repeat")
LAYOUTS=48


def trial_plan():
    TRIAL.mkdir(exist_ok=True)
    checked(read(OUT/"fit.json")["hashes"]["gru.npz"]==digest(PATH),"Wrong weights")
    old=read(ARCH/"confirm"/"manifest.json")["sha256"]
    for name,h in old.items():
        checked(digest(ROOT.parent/name)==h,"Source mismatch "+name)
    files=[ROOT/(x+".py") for x in ("g6_gpu","g6_trial","g6_data","g6_route","g6_live","g3_report",
                                    "exit_rollout","paired_review")]+[PATH,OUT/"fit.json",OUT/"effects.json"]
    old.update({p.relative_to(ROOT.parent).as_posix():digest(p) for p in files})
    cfg=dict(seeds=SEEDS,dr_seed=DR,layouts_per_domain=LAYOUTS,opponents=RIVALS_,arms=list(ARMS),
        order="opponent, layout, candidate red then white. DR runs gate first.",
        sensors="Both camera only, shared localization. First gold event. Identical checkpoint at tick 26.",
        features=list(FEATURES),decision="if alive and G5 eligible and P(direct wins)-P(PPO wins)>limit",
        limit=LIMIT,release="same G5 obstacle/proximity/time rule",start=START,stop=STOP,
        primary="Pure wins, all common valid pairs and both colors. Carry PPO when no action changed.",
        controls="Also report full raw suffix, same PPO replay, risks, and both domains. No promotion on exploratory data.",
        ci="8192 layout bootstrap resamples within domain, keeping opponents and colors together",
        sha256=old)
    save(TRIAL/"plan.json",cfg)
    return cfg


def validate(raw,tag):
    checked(raw["tag"]==tag and raw["seed"]==SEEDS[tag] and raw["dr_seed"]==DR,"Seed")
    checked(raw["protocol"]==digest(TRIAL/"plan.json") and raw["tracker_count"]==0,"Protocol")
    shape=(len(RIVALS_),LAYOUTS,2)
    n=int(np.prod(shape))
    context=raw["context"]
    x=np.asarray(context["x"],np.float32)
    alive=np.asarray(context["alive"],bool)
    checked(x.shape==(n,len(FEATURES)) and alive.shape==(n,) and not x[~alive].any(),"Context")
    mask,m=recommendation(x,params(PATH))
    use=mask & alive
    checked(np.array_equal(use,context["request"]) and np.allclose(context["margin"],m,atol=2e-6),"Decision mismatch")
    arms=raw["arms"]
    checked(set(arms)==set(ARMS) and len(set(v["prefix"] for v in arms.values()))==1,"Fork state")
    checked(len(arms["ppo"]["prefix"])==64,"Prefix signature")
    dr=np.asarray(raw["dr"])
    checked(np.isfinite(dr).all() and dr.shape[0]==LAYOUTS,"Domain parameters")
    side=np.arange(n)%2
    idx=np.arange(n)
    rows=[]
    for arm in ARMS:
        row=arms[arm]
        cmd=np.asarray(row["cmd"])
        ref=np.asarray(arms["ppo"]["cmd"])
        unchanged=np.ones((n,2),bool)
        if arm=="gate":
            unchanged[idx,side]=~use
        checked(cmd.shape==(n,2,2) and np.isfinite(cmd).all() and np.array_equal(cmd[unchanged],ref[unchanged]),"First control")
        trace=np.asarray(row["trace"])
        pushes=(trace>0).sum(1)
        releases=(trace<0).sum(1)
        checked(trace.shape==(n,STOP-START+1) and np.isin(trace,[-1,0,1]).all(),"Trace")
        checked(np.array_equal(pushes>0,use & (arm=="gate")) and (pushes<=STOP-START).all(),"Override")
        expected=np.arange(trace.shape[1])[None,:]
        checked(np.array_equal(trace>0,expected<pushes[:,None]) and (releases<2).all()
                and not ((trace<0)&(expected!=pushes[:,None])).any(),"Non-contiguous action")
        w=np.asarray(row["winner"])
        v=np.asarray(row["valid"],bool)
        t=np.asarray(row["gold_time"])
        touched=np.asarray(row["score"])>0
        board=np.where(touched.sum(1)==1,touched.argmax(1),-1)
        checked(v.shape==(n,) and np.array_equal(v,np.asarray(row["health"])==0),"Health")
        checked(np.array_equal(board[v],w[v]) and np.array_equal((t>0)[v],touched.any(1)[v]),"Scoring")
        checked(((t>=0)&(t<=60.0001)).all() and np.array_equal(alive[v],((t==0)|(t>START*.15+.0005))[v]),"Live decision")
        risk=np.asarray(row["foul_counts"])[idx,side]
        checked(risk.shape==(n,3) and (risk>=0).all(),"Foul counts")
        rows.append(np.stack([v,w==side,w==1-side,w<0,risk.any(1),t,pushes,*risk.T],1).reshape(*shape,-1))
    values=np.stack(rows)
    return dict(out=values,mask=use.reshape(shape),keep=values[...,0].astype(bool).all((0,-1)),
                first_changed=int((ref[idx,side]!=np.asarray(arms["gate"]["cmd"])[idx,side]).any(1).sum()))


def summary(groups):
    keep=np.stack([q["keep"] for q in groups])
    m=np.stack([q["mask"] for q in groups])
    base,gate,repeat=np.stack([q["out"] for q in groups],axis=1)
    applied=np.where(m[...,None],gate,base)
    drift=np.where(m[...,None],repeat,base)
    def counts(a):
        r=a[keep]
        return dict(n=int(r[...,0].sum()),wins=int(r[...,1].sum()),losses=int(r[...,2].sum()),
            undecided=int(r[...,3].sum()),win_pct=round(100*float(r[...,1].mean()),3),
            risky=int(r[...,4].sum()),risk_types=r[...,7:].sum((0,1)).astype(int).tolist(),
            wins_7_95s=int(((r[...,5]<=7.9505)&(r[...,1]>0)).sum()))
    def cmp(a,b,i=1):
        return compare("win" if i==1 else "risky",a[...,i],b[...,i],keep)
    return dict(raw_pairs=int(m.size),used_pairs=int(2*keep.sum()),requests=int(m[keep].sum()),
        cmd_changed_including_dropped=sum(q["first_changed"] for q in groups),
        ppo=counts(base),gate=counts(applied),full=counts(gate),repeat=counts(repeat),
        primary=cmp(base,applied),risk=cmp(base,applied,4),full_vs_ppo=cmp(base,gate),
        drift=cmp(base,repeat),drift_requested=cmp(base,drift),vs_repeat_requested=cmp(drift,applied),
        by_opponent={o:compare("win",base[:,i:i+1,...,1],applied[:,i:i+1,...,1],keep[:,i:i+1]) for i,o in enumerate(RIVALS_)})


def report():
    trial_plan()
    data={tag:validate(read(TRIAL/(tag+".json")),tag) for tag in SEEDS}
    result={k:summary([v]) for k,v in data.items()}
    result["pooled"]=summary(list(data.values()))
    result["sha256"]={s:digest(TRIAL/(s+".json")) for s in ["plan",*SEEDS]}
    save(TRIAL/"audit.json",result)
    print(result["pooled"])
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["freeze","report"])
    if cli.parse_args().mode=="freeze":
        trial_plan()
        print(TRIAL/"plan.json",digest(TRIAL/"plan.json"))
    else:
        report()
