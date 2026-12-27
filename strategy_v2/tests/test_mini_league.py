"""No GPU, no actuators. Exercise both sides, causal grouping and archived complete cases."""
import csv
from pathlib import Path

import numpy as np
import pytest

from strategy_v2.mini_league import masks
from strategy_v2 import mini_league_eval as ev
from strategy_v2 import mini_league_score as score


def test_learner_and_peer_sensors():
    wheels,sensors=masks([0,1,0,1],["self_play","self_play","nn:foo","v2_exile_raider"])
    assert wheels.tolist()==[[1,1],[1,1],[1,0],[0,1]]
    assert sensors==[(False,False),(False,False),(False,True),(True,False)]
    with pytest.raises(ValueError):
        masks([0,-1],["self_play","x"])
    with pytest.raises(ValueError):
        masks([1],[])


def test_split_and_schedules():
    sets={}
    for case in ev.CASES:
        trials=[(d,*p) for d,x in ev.schedule(case) for p in ev.inputs(x)]
        assert len(set(trials))==len(trials)
        sets[case]=set(trials)
    assert sets["low"]==sets["peer"]<sets["standard"]
    assert len(sets["standard"])==768


def test_race_order_and_delta():
    for x,y,expected in ((-1,-1,"same_or_none"),(4,4,"same_or_none"),(8,-1,"our_first"),
                         (10,5,"rival_first"),(-1,30,"rival_first"),(0,2,"our_first")):
        assert score.race(dict(first_tick=x,opp_tick=y))==expected
    rows=[{"a":dict(won=x),"b":dict(won=y)} for x,y in [(1,0),(0,1),(1,1),(1,0)]]
    assert score.delta(rows,"a","b")==dict(added=2,lost=1,delta_pp=25.)


ROOT=Path(__file__).resolve().parents[1]/"results/mini_league"
TRIALS=ROOT/"holdout"


def test_recount_from_raw():
    total=score.summarize(TRIALS)
    assert total==score.read(ROOT/"score.json")
    for case,n in (("standard",768),("low",384),("peer",384)):
        result=total[case]
        z=result["joint"]
        assert z["n"]+result["invalid"]==n
        for key in ("domain","role","opening_order"):
            assert sum(x["n"] for x in result[key].values())==z["n"]
        x=result["league_vs_old"]
        assert x["added"]-x["lost"]==z["league"]["wins"]-z["old"]["wins"]
        assert sum(result["opening_skills"]["league"].values())==z["n"]
        assert result["untrained_roles"]["n"]<=z["n"]
    assert score.digest(ROOT/"trained.json")==score.read(TRIALS/"protocol.json")["trained"]
    assert score.digest(ROOT/"train_log.json")==score.read(ROOT/"trained.json")["hashes"]["train_log.json"]


@pytest.mark.parametrize("change",["duplicate","missing","wrong_arm","wrong_seed","unsynced","no_replica"])
def test_bad_trial_rejected(change,tmp_path):
    domain,start=next(ev.schedule("standard"))
    name=f"standard_{domain}_{start}.csv"
    with (TRIALS/name).open(newline="") as f:
        rows=list(csv.DictReader(f))
    if change=="duplicate":
        rows.append(rows[0])
    if change=="missing":
        rows.pop()
    if change=="wrong_arm":
        rows[0]["arm"]="other"
    if change=="wrong_seed":
        rows[0]["seed"]="-1"
    if change=="unsynced":
        rows[0]["same"]="0"
    if change=="no_replica":
        rows[-1]["alerts"]=int(rows[-1]["alerts"])+1
    with (tmp_path/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        score.checked(tmp_path/name,"standard",domain,start)


def test_export_evidence():
    proof=score.read(ROOT/"export.json")
    meta=score.read(ROOT/"trained.json")
    assert proof["model_sha256"]==meta["hashes"]["mini_gold.onnx"]
    assert proof["n_decisions"]>1000 and proof["n_sequences"]==192
    assert all(np.isfinite(v) for v in proof["max_error"].values())
    assert 0<=proof["skill_mismatches"]<=proof["n_decisions"]
    assert 0<=proof["switch_mismatches"]<=proof["n_decisions"]
    assert proof["switch_mismatches"]==proof["skill_mismatches"]==0


def test_speed_factorial_and_independent_replication():
    from strategy_v2.mini_speed_score import summarize
    data=summarize(ROOT)
    assert data==score.read(ROOT/"speed_score.json")
    assert data["prior_checks"]==1152 and data["repeats"]==384
    for name in ("totals","noise","fixed"):
        d=data[name]
        assert d["repeat"]==d["65"]
        for k in ("30","40","50","60","65"):
            assert d[k]["mean_allocated_mm_s"]<=int(k)*10
    for pair,contrast in data["contrasts"].items():
        a,b=pair.split("_vs_")
        assert contrast["added"]-contrast["lost"]==data["totals"][a]["wins"]-data["totals"][b]["wins"]
