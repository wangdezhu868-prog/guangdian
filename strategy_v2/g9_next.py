"""Exploratory transfer audit and a frozen hypothesis for a *future* GPU run."""
from pathlib import Path
import numpy as np
from strategy_v2.g9_data import OUT,ROOT,load,read,checked,save,digest,plate_bits,FT,SHAPE,RIVALS_,SEEDS
from strategy_v2.g9_live import predict,read_model
from strategy_v2.g9_report import contrast
from strategy_v2.g8_inputs import decision
from strategy_v2.g6_report import paired_gain

GATE=ROOT/"results"/"g8"/"gate.npz"
START=27_190_000
STEP=10_000
PAIRS=10


def request(frames,state,pressed,valid):
    """T20 decision using the original G8 model plus one previous binary pressure frame."""
    x,eligible,skill=decision(frames,state)
    model=read_model(GATE)
    checked(str(model["kind"])=="forest" and float(model["gate"])==.08,"Frozen G8 gate")
    a=np.asarray(pressed)
    u=np.asarray(valid)
    checked(a.shape==(len(x),4) and u.shape==(len(x),) and u.dtype==bool,"Expected one 4-bit vector plus validity per row")
    checked(a.dtype==bool,"Use Boolean readings and explicit validity")
    raw=eligible[:,0]&(predict(x,model)[:,0]>.08)
    return raw&u&~a.any(1),raw,skill


def freeze():
    ranges=[dict(standard=START+i*STEP,random=START+i*STEP+5000,layouts=48) for i in range(PAIRS)]
    paths=[Path(__file__),ROOT/"g8_inputs.py",ROOT/"g8_live.py",ROOT/"g9_inputs.py",ROOT/"g9_gpu.py",
           GATE,OUT/"selection.json",OUT/"plan.json"]
    record=dict(
        origin="Hypothesis fixed AFTER seeing all G9 results. No new evaluation data or promotion.",
        setup="294 mm rigid fixed-yaw boxes, camera-only rivals, shared localization, first goal up to 60s, paired colors.",
        batch=ranges,dr_seed=27_399_401,opponents=RIVALS_,n_layouts=960,n_starts=9600,
        action="Original PPO through tick 19. At tick 20 use request() once. Eligible G8 >0.08 AND all four switches released AND valid. Force fastest legal 0/2/10 once. No later intervention.",
        sensor="Final substep normal projection per face. 0.06/0.03 N on/off. Start at t=12 and use reading through t=19, delivered at t=20. Any expired/invalid sensor -> PPO.",
        design="Reuse exact t20 state for all three arms: PPO, repeat, race. Nonrequests inherit PPO. Reverse branch order in randomized batches. Exclude incomplete colors or invalid health for any arm.",
        outcome="All complete paired pure wins vs first PPO. Ties and unresolved count zero. 8192 board bootstrap draws, stratify by domain. Report both domains, risks and repeat.",
        guard="Require paired 95% lower bound >0, positive gain in both domains, no increased raw foul-flag rate and no reversal vs requested repeat. Sim evidence only.",
        secondary="Compare vs unmasked G8 and report veto count. Identical actions provide no evidence that switches help. No threshold changes or early stopping.",
        hashes={s.relative_to(ROOT.parent).as_posix():digest(s) for s in paths})
    save(OUT/"next.json",record)
    return record


def summary(d):
    b=plate_bits(d["measured"])[:,FT]
    valid=d["keep"]&d["active"][:,0,0]
    switch,raw,_=request(d["frames"][:,:3],d["state"][:,0],b,valid)
    asked=np.where(switch,2,0)
    own=d["labels"][:,0,0,1]
    report=dict(vs_ppo=contrast(d,asked),vs_repeat_requested=contrast(d,asked,1),
                baseline=contrast(d,np.zeros(len(b),int)),vs_g8=contrast(d,asked,np.where(raw,2,0),False),groups={})
    flag=b.any(-1)
    for label,sel in (("all",valid),("no_signal",~flag),("signal",flag),("no_signal_own",~flag&own),
                      ("signal_own",flag&own),("no_signal_gate",~flag&raw),("no_signal_gate_own",~flag&raw&own),
                      ("signal_gate",flag&raw),("no_signal_below_gate",~flag&~raw),
                      ("standard",d["domain"]==0),("random",d["domain"]==1),
                      *[(r,d["opponent"]==j) for j,r in enumerate(RIVALS_)]):
        k=valid&sel
        w=d["win"][k,:3]
        v=np.where(switch[k],w[:,2],w[:,0])
        y=v-w[:,0]
        report["groups"][label]=dict(n=len(w),requested=int(switch[k].sum()),own=int(own[k].sum()),
                ppo_repeat_race=w.sum(0).astype(int).tolist(),selected=int(v.sum()),
                better=int((y>0).sum()),worse=int((y<0).sum()),
                delta=paired_gain(y,d["board"][k],d["domain"][k]) if len(w) else None)
    return report


def main():
    protocol=freeze()
    p=load("train")
    t=load("test")
    fields=("keep","frames","state","active","side","board","domain","opponent","win","pending","risk","labels","measured")
    combined={k:np.concatenate([p[k],t[k]]) for k in fields}
    # The pooled sample contains four distinct batches; keep bootstrap standard/DR x development/test apart.
    combined["domain"]=combined["domain"].copy()
    results=dict(train=summary(p),test=summary(t))
    # Accumulate fixed batch comparisons without recalculating per-group, sparse-board intervals.
    bits=plate_bits(combined["measured"])[:,FT]
    switch,raw,_=request(combined["frames"][:,:3],combined["state"][:,0],bits,combined["keep"])
    future={s+j for b in protocol["batch"] for s in [b["standard"],b["random"]] for j in range(b["layouts"])}
    checked(len(future)==protocol["n_layouts"] and future.isdisjoint(combined["board"]),"New seeds")
    results.update(pooled=contrast(combined,np.where(switch,2,0)),vetoes=int((raw&~switch).sum()),
                protocol=digest(OUT/"next.json"),claim="Post-hoc analysis only. G8 is external to G9 train and test.")
    save(OUT/"transfer.json",results)
    print(results["pooled"]["primary"],"vetoes",results["vetoes"])


if __name__=="__main__":
    main()
