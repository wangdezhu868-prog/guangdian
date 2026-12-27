"""Test a reaction-informed continuation against the frozen whole294 controller."""
from strategy_v2.pulse_data import ROOT,digest,read,save
OUT=ROOT/"results/reply294"
MODEL=OUT/"model"
LOCK=OUT/"protocol.json"
SETS={"fixed":(32600000,False,96),"noise":(32610000,True,96)}
PREV=ROOT/"results/whole294"
def protocol():
    from strategy_v2 import reserve_arena as sample,reserve_data as records
    from strategy_v2.whole294_gpu import protocol as prior
    assert prior()==read(PREV/"protocol.json")
    assert read(PREV/"report.json")["paired"]["pass"]
    old=set()
    for exp in ("reserve","confirm294","whole294"):
        for start,_,n in read(ROOT/"results"/exp/"protocol.json")["domains" if exp=="confirm294" else "sets"].values():old.update(range(start,start+n))
    for start,_,n in SETS.values():assert not old.intersection(range(start,start+n))
    return dict(sets=SETS_AS_JSON(),roles=sample.ROSTER,world=sample.base.setup(),
       previous=digest(PREV/"report.json"),controlled=digest(PREV/"protocol.json"),
       inherited={k:digest(ROOT/k) for k in ("reply294_trial.py","reserve_arena.py","reserve_data.py","reserve_report.py","reserve_inputs.py","pulse_arena.py","watch_metric.py","confirm294_eval.py","reserve_backward.py","whole294_plan.py","whole294_eval.py","lanes_motion.py","end_actions.py")},
       schedule="Frozen read feedback through 102 s, same conditional probe/direct selection on both methods. 105 forks continue, clear and deliver, and 111 three actions per parent plus repeated all-continue suffix. Match only selected legal paired paths. Reuse identical trajectories on identical paths.",
       primary="New reaction model with local response feedback vs whole294 frozen greedy 105 and 111, external 8, 2 sides. Paired win difference including PPO gold for draws, unresolved counts as non-win. Stratified 16384 board-cluster draws, require lower percentile >0 and no increase in matches with fresh alerts after 102. Report all-arm returns, fixed, noise, sides, roles, family regulation, full match flags separately.",
       secondary="Actual opponent displacement and response, hold-mid, tree, no feedback and no-influence ablations. The opponent policy and actual requested commands are labels only. No test scores or movement labels before sealing the final candidates. No use of test layouts for training or parameter selection.")
def SETS_AS_JSON():return {k:list(v) for k,v in SETS.items()}
def bind():
    from strategy_v2 import reserve_arena as sample,reserve_data as records
    for m in (sample,records):
        m.SETS=SETS;m.OUT=OUT;m.LOCK=LOCK
    records.protocol=protocol
    return sample,records
if __name__=="__main__":
    import sys
    task=sys.argv[1]
    if task=="lock":
        OUT.mkdir(exist_ok=True)
        MODEL.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,protocol());print(digest(LOCK))
    else:
        assert read(LOCK)==protocol()
        purpose,tag=task.split("-")
        assert tag in SETS
        sample,_=bind()
        if purpose=="gold":
            sample.base.SETS,sample.base.OUT,sample.base.LOCK=SETS,OUT,LOCK
            sample.base.gold(tag)
        elif purpose=="play":
            if (OUT/tag).exists():raise FileExistsError(tag)
            sample.run(tag)
        else:raise ValueError(purpose)
