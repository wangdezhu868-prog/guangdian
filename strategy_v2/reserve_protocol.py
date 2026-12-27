"""Precommitted held-out boards for 102/105/111 s feedback and coast verification."""
import sys
from strategy_v2 import pulse_arena as base
from strategy_v2.pulse_data import ROOT,read,save,digest
from strategy_v2.relay_protocol import LOCK as PREV,plan as previous
OUT=ROOT/"results/reserve"
MODEL=OUT/"model"
LOCK=OUT/"protocol.json"
SETS={"fit":(23000000,True,96),"fixed":(23010000,False,96),"noise":(23020000,True,96)}
ROSTER=base.ROSTER
def protocol():
    assert previous()==read(PREV)
    return dict(sets={k:list(v) for k,v in SETS.items()},roles=ROSTER,base=digest(PREV),
        files={p:digest(ROOT/p) for p in ("reserve_protocol.py","reserve_arena.py","relay_rules.py","relay_arena.py",
              "arena_v2.py","feint_arena.py","flow_features.py","pulse_arena.py","mind_arena.py","../win_lab/device_arena.py")},
        actions=["continue","clear","deliver"],order="index 3*second+third, index 9 repeats continue from 111.",
        scope="At 102 seconds apply frozen selective entry. At 105 and 111 all fresh observations permit new actions, including after no earlier entry. Apply previous velocity guard after any release.",
        primary="External 8 roles. Fixed and noise combined. Compare frozen reserve controller vs always continue after selective at 102. Use actual selected branches with healthy two-way match, no gain for unresolved tiebreak. Require 95% paired 16384 board cluster lower limit > 0 and no additional games with new warnings since 102.",
        exploratory="Same first decision, GRU vs no delivery vs continuation, late policy and ablations. All 10 leaves healthy separately. Self-play 4 roles use regulation only, no tiebreak.",
        training="Use only fit for new model gradients and calibration. Freeze models, input transformation and play rules before scoring held domains. Do not use branch IDs, points, simulator commands, rival identity or full board as features.",
        provenance="New boards for both regular and external gold. Initial policy, original relay and reaction models frozen. Direction change from paired actions, not mental intent.")
if __name__=="__main__":
    tag=sys.argv[1]
    if tag=="freeze":
        if LOCK.exists():raise FileExistsError()
        save(LOCK,protocol())
    else:
        assert read(LOCK)==protocol() and tag in ("fixed","noise")
        base.SETS=SETS
        base.OUT=OUT
        base.LOCK=LOCK
        base.gold(tag)
