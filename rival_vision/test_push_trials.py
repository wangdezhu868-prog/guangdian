"""Reproduce all trajectories, including blind rows and false alarms."""
import json
from pathlib import Path

import numpy as np
import pytest

from . import push_memory as pm, push_follow as pf, push_guard as pg, push_consensus as pc
from . import push_trials as pt, push_quality as pq
from .contact_view_scene import arrange, LAYOUTS, PROBES, CHECK

ROOT = Path(__file__).resolve().parent/"results"/"push_trials"


def p(x, team="white", kind="pawn"):
    return dict(x=x,y=1000.,team=team,kind=kind)


def test_matching_uses_no_id_and_handles_duplicates():
    items = [p(500),p(572),p(644,"red")]
    assert pf.paired(items,[p(596),p(524),p(632,"red")]) == {0:1,1:0,2:2}
    assert pf.paired(items,[p(500,"red"),p(644,"white")]) == {}
    assert pf.paired([],items) == pf.paired(items,[]) == {}
    assert pf.signed("white_rook") == -5 and pf.signed("red_king") == 10
    assert pf.signed("white_unknown") is None and pf.signed(None) is None


def test_velocity_is_derived_from_exposures_and_can_miss():
    f = pf.Center(np.array([200., 240.]))
    assert np.allclose(f.step(), [200.,240.])
    assert f.observe(np.array([225.,240.])).tolist() == [25.,0.]
    assert f.step()[0] == pytest.approx(250.,abs=.2)
    f.step()
    assert f.observe(np.array([285.,240.])).tolist() == [30.,0.]


def test_repeated_labels_are_not_votes():
    prior = [p(500),p(572),p(644,"red"),p(720,"red","king"),p(800,"red","unknown")]
    obs = [p(400),p(450),p(644,"red"),p(753.5,"red","king"),p(860,"red","unknown")]
    assert pc.evidence(obs,prior) == (2,0)
    assert pc.evidence([p(644,"red"),p(753.501,"red","king")],prior) == (2,1)
    assert pc.evidence([],[]) == (0,0)
    assert pg.mismatch([p(400)],prior)
    assert not pg.mismatch([p(572)],prior)
    assert pc.evidence([p(400)],prior) == (0,0)


def test_causal_switch_requires_two_and_strict_majority():
    initial = [p(500),p(600,"red"),p(700,"red","rook"),p(800,"white","king")]
    def row(i, hits):
        return dict(ms=50+i*150,decision=150+i*150,pieces=hits,regions=[],
                    start=[1500.,1000.],end=[1500.,1000.])
    def move(k):
        return [dict(a,y=1050. if j<k else 1000.) for j,a in enumerate(initial)]
    stream = [row(i,move(k)) for i,k in enumerate((0,1,2,3,0))]
    frames = list(pc.play(iter(stream)))
    assert [r["fallback"] for r in frames] == [False,False,False,True,True]
    assert frames[:3] == list(pc.play(iter(stream[:3])))
    for frame in frames:
        choices = frame["positions"]
        assert choices["consensus"] == choices["two_frame" if frame["fallback"] else "full"]
    with pytest.raises(ValueError,match="cadence"):
        list(pf.play([stream[0],stream[2]]))


def test_distinct_boards_and_unseen_configuration_rejected():
    original = json.loads(pf.CASES["center"].read_bytes())["reference"]["initial_mm"]
    variants = [arrange(original,n) for n in LAYOUTS+PROBES+CHECK]
    assert len({json.dumps(v) for v in variants}) == len(variants) == 13
    for v in variants:
        x = np.asarray(v)
        assert np.min(np.linalg.norm(x[:,None]-x[None,:],axis=-1)+np.eye(14)*1000) > 67.
    with pytest.raises(ValueError,match="unknown"):
        arrange(original,"extra")


def test_archived_layouts_recount_and_empty_transition():
    summary = pt.run(ROOT/"logs")
    assert summary["after"]["stock"]["hits"] == 198
    assert summary["after"]["full"]["hits"] == 345
    s = summary["cases"]["near"]["scores"]["full"]
    assert s["straddling"]["all"]["n"] == 0
    assert s["after"]["all"]["n"] == 196


def test_observation_and_guard_archives():
    report = pf.study()
    assert report == json.loads((ROOT/"follow.json").read_bytes())
    assert report["additional"]["two_frame"]["opposite"] == 0
    z = pg.run(ROOT/"probes")
    assert z["probes"]["guard"] == z["probes"]["two_frame"]
    assert z["probes"]["full"]["opposite"] == 66


def test_confirmatory_data_uses_frozen_predictors_and_exact_pixels():
    results = pc.run(ROOT/"check",pixels=True)
    assert results["sent_frames"] == 0 and len(results["cases"]) == 13
    for case in results["cases"].values():
        assert len(case["evidence"]) == 17
        first = next((ms for ms,n,k in case["evidence"] if k >= 2 and k*2 > n),None)
        assert first == case["fallback_ms"]
    stats = results["check"]
    assert [stats[k]["n"] for k in stats] == [644]*3
    assert [stats[k]["value"] for k in ("full","consensus")] == [422,476]
    assert [stats[k]["opposite"] for k in ("full","consensus")] == [53,5]


def test_policy_slot_value_and_unknowns():
    rows = [[500,900,0,5,.1,.14], [450,900,1,3,.2,.45], [540,900,-1,1,0,.18],
            [560,900,0,10,-1,.9], [420,900,0,10,0,.139]]
    items = pq.original(dict(policy_execution=dict(plan=dict(tracks=rows))))
    assert items == [(500,900,5),(450,900,-3),(540,900,None)]
    result = pq.judge(items,dict(xy_mm=[[500,900],[450,900],[540,900]]),
                      ["red_rook","red_cannon","white_pawn"])
    assert result == dict(n=3,hits=3,extra=0,value=1,opposite=1,unknown=1)


def test_recount_active_belief_values():
    z = pq.report()
    assert z == json.loads((ROOT/"quality.json").read_bytes())
    total = z["total"]
    assert total["stock"] == dict(n=644,hits=242,extra=154,value=191,opposite=7,unknown=13)
    assert total["consensus"]["value"] == 476 and total["consensus"]["opposite"] == 5
