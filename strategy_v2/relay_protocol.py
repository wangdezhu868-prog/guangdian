"""Frozen one-change test for direct clearing. Subsequent actions use separate evaluations."""
import sys
from strategy_v2 import pulse_arena as base
from strategy_v2.pulse_data import ROOT,OUT as PULSE,MODEL as PRIOR,read,save,digest
OUT=ROOT/"results"/"relay"
MODEL=OUT/"model"
SETS={"standard":(22000000,False,96),"random":(22010000,True,96)}
ROSTER=base.ROSTER
LOCK=OUT/"protocol.json"
ARMS=[[0,0],[1,0],[2,0],[0,0],[1,1],[1,2],[2,1],[2,2]]
def plan():
    assert base.plan()==read(base.LOCK)
    boards=set(read(PRIOR/"main.json")["boards"])
    for name in ["main","noise","confirm"]:
        m=read(PULSE/name/"manifest.json")
        boards.update(range(m["first_seed"],m["first_seed"]+m["layouts"]))
    assert all(not boards.intersection(range(s,s+n)) for s,_,n in SETS.values())
    return dict(sets={k:list(v) for k,v in SETS.items()},versions={k:digest(ROOT/k) for k in
          ("relay_protocol.py","pulse_arena.py","pulse_forest.py","watch_alt.py","end_actions.py","mind_features.py","watch_metric.py")},
          parent=digest(base.LOCK),observer=digest(PRIOR/"extra.npz"),evidence=digest(PULSE/"breakdown.json"),
          roles=ROSTER,arms=ARMS,original="At 102s old fresh guarding score margin less than -.14 forces probe. Otherwise untouched.",
          treatment="If and only if original would stay, guarding and fresh, and frozen original tree argmax is direct with positive gain at 102, replace stay by direct. Everything else unchanged. No intervention at 78. No second override for either main policy. Both use the same DWA on release.",
          primary="External mixed both sets. Shared actual gold on regulation ties. Matched positive wins on all valid old and direct-control pairs. Identical action shares exact branch. Board-stratified paired bootstrap 16384, 95%. Require lower>0 and no increase in games with added warning since 102s. Repeat-stay drift and per-environment separately.",
          secondary="Read, old and selective. Internal 4 roles, use regulation points only. On complete eight forks, also evaluate future decisions. Train continuation on standard only. Never use random results to fit.",
          times=[102.,105.],second=["continue","raid","deliver"],labels="Opponent direction and turn under each option at +1.2/3/6s. Real logs, commands and scores held out of action selection.")
if __name__=="__main__":
    name=sys.argv[1]
    if name=="freeze":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan())
    else:
        assert read(LOCK)==plan()
        base.SETS=SETS
        base.OUT=OUT
        base.LOCK=LOCK
        base.gold(name)
