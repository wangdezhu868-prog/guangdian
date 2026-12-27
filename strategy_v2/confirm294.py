"""Prospective repeat of the exploratory two-stage ExtraTrees result, on new boards only."""
import sys
from strategy_v2 import reserve_protocol as old, reserve_arena as arena, reserve_data as data
from strategy_v2.reserve_report import SEAL,selection
from strategy_v2.reserve_protocol import ROOT,MODEL,ROSTER,digest,save,read,base
OUT=ROOT/"results/confirm294"
LOCK=OUT/"protocol.json"
SETS={"fixed":(24100000,False,96),"noise":(24110000,True,96)}
def protocol():
    assert old.protocol()==read(old.LOCK) and selection()==read(SEAL)
    meta=read(MODEL/"back.json")
    assert meta["selection"]==digest(SEAL) and meta["source"]==digest(ROOT/"reserve_backward.py")
    for k,v in meta["models"].items():assert digest(MODEL/("back_"+k+".npz"))==v["sha"]
    used=set(meta["fit_boards"])
    for s,_,n in old.SETS.values():used.update(range(s,s+n))
    for s,_,n in SETS.values():assert not set(range(s,s+n))&used
    return dict(domains={k:list(v) for k,v in SETS.items()},roles=ROSTER,parent=digest(old.LOCK),selection=digest(SEAL),
        back=digest(MODEL/"back.json"),exploration=digest(old.OUT/"candidates.json"),
        code={k:digest(ROOT/k) for k in ("confirm294.py","reserve_backward.py","reserve_back_live.py","reserve_metrics.py","reserve_data.py","reserve_play.py","reserve_tree.py","watch_metric.py")},
        primary="Frozen greedy vs selective. Same release 102. Independent 105 and 111 predictions; choose when fresh and estimated advantage > 0.025. Only both selected branches valid. Eight external roles both sides, fixed & noise combined. Tie to shared PPO gold; unresolved no win. Stratified paired bootstrap by board, 16384 samples. Pass iff win difference 95% lower bound > 0 and net games with any added alert <= 0. No pooling with discovery results.",
        secondary="Report domain, self-play regular utility, all paths complete, raw versus relay, max, reserve and repeat. First move switch, hybrid alternatives and role breakdowns exploratory only. No controller change.")
def setup():
    assert read(LOCK)==protocol()
    for mod in (arena,data,base):mod.OUT,mod.LOCK,mod.SETS=OUT,LOCK,SETS
    data.protocol=protocol
if __name__=="__main__":
    tag=sys.argv[1]
    if tag=="freeze":
        OUT.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,protocol())
        print("locked",digest(LOCK))
    else:
        setup()
        mode,domain=tag.split("-")
        assert domain in SETS and mode in ("gold","play")
        if mode=="gold":base.gold(domain)
        else:arena.run(domain)
