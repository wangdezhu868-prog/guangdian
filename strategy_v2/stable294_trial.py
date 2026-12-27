"""New paired 294 mm trials on the canonical sparse solver. Independent of all earlier records."""
import sys
from strategy_v2.stable294 import ROOT,OUT
from strategy_v2.pulse_data import read,digest,save
from strategy_v2.stable294_engine import install
from strategy_v2.stable294_data import MODEL
SETS={"fixed":(35100000,False,96),"noise":(35110000,True,96)}
LOCK=OUT/"design.json"
def design():
    from strategy_v2 import reserve_arena as a
    from strategy_v2.reply294_trial import LOCK as old,protocol
    from strategy_v2.both294_eval import seal,SEAL
    info=install()
    assert read(old)==protocol()
    assert read(SEAL)==seal()
    past=set(read(MODEL/"fit.json")["boards"])
    tested=set()
    for base,_,n in SETS.values():
        for offset in (0,800000):
            ids=set(range(base+offset,base+offset+n))
            assert not (ids&tested or ids&past)
            tested.update(ids)
    return dict(files={f:digest(ROOT/f) for f in ("stable294_trial.py","stable294_data.py","stable294_net.py","stable294_policy.py",
         "results/stable294/model/net.json","results/stable294/model/fit.json","results/reply294/protocol.json","results/both294/seal.json",
         "reserve_data.py","reserve_arena.py","watch_metric.py","whole294_metrics.py","reserve_report.py","pulse_arena.py")},
        engine=info,geometry=a.base.setup(),roles=list(a.ROSTER),sets={k:list(v) for k,v in SETS.items()},
        primary="both versus whole, actual win includes shared PPO gold for external draws. Planned secondary both_guard and safe_net versus whole. Same 102 opener. Fixed plus DR. Board clusters, 16384 stratified percentile resamples. No promotion if 95% lower <= 0, increased games with warnings after t102, or replay drift.",
        secondary="All other contrasts descriptive only. Require a positive 98.34% lower interval bound for the corresponding win contrast within the family of three (Bonferroni) for promotion, no increase in full-match alert games. Siblings regulation only. Report all-healthy and pair-specific.")
def bind():
    from strategy_v2 import reserve_arena as a,reserve_data as b
    for z in (a,b):z.OUT=OUT;z.SETS=SETS;z.LOCK=LOCK
    b.protocol=design
    return a,b
if __name__=="__main__":
    task=sys.argv[1]
    if task=="lock":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,design());print(digest(LOCK))
    else:
        install()
        assert read(LOCK)==design()
        a,_=bind()
        key,tag=task.split("-")
        if tag not in SETS:raise ValueError(tag)
        if key=="gold":
            a.base.SETS,a.base.OUT,a.base.LOCK=SETS,OUT,LOCK
            a.base.gold(tag)
        elif key=="play":
            if (OUT/tag).exists():raise FileExistsError(tag)
            a.run(tag)
        else:raise ValueError(key)
