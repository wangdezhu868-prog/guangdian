"""First-divergence, brake priority, inward opponent and sample integrity."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from . import quality_release as r, quality_turn as turn

p,q,runs = r.p,r.q,r.runs


def sample(mode="near",angle=None,seed=8130000,dx=415):
    k = seed,dx,"return","watch","fixed"
    folder = "matches" if mode=="near" else "release" if angle is None else "inward"
    option = mode if angle is None else f"{angle:g}_{mode}"
    return runs.unpack(q.filename(q.ROOT/folder,option,k)),k


def test_scoped_turn_restores_track_and_vehicle_after_failure():
    old = p.c.path,p.Vehicle
    with pytest.raises(RuntimeError):
        with turn.world(3.75,"reserve"):
            assert p.Vehicle is turn.Car
            raise RuntimeError("simulated exception")
    assert old==(p.c.path,p.Vehicle)


@pytest.mark.parametrize("angle",turn.ANGLES)
def test_reversal_is_indistinguishable_until_half_second_and_respects_limits(angle):
    t = np.arange(391)/200.
    path = np.array([turn.path(angle,"return",415,s) for s in t])
    nominal = np.array([p.c.path("return",415,s) for s in t])
    np.testing.assert_array_equal(path[:101],nominal[:101])
    v = np.diff(path,axis=0)*200
    assert np.linalg.norm(v,axis=1).max()<=650.+1e-6
    assert np.linalg.norm(np.diff(v,axis=0)*200,axis=1).max()<=1800.+1e-6
    if angle==0:
        np.testing.assert_allclose(path,nominal,rtol=0,atol=1e-9)
    else:
        assert path[-1,0]<nominal[-1,0] and path[-1,1]>nominal[-1,1]


def test_pending_clear_and_stale_brake_cannot_be_overridden():
    z,k = sample("tap")
    with turn.world(0.,"tap"):
        p.replay(z)
    guards = [s["motion"]["guard"] for s in z["moving_samples"]]
    i = next(i for i,g in enumerate(guards) if g["action"]=="advance")
    assert 100<guards[i]["age_ms"]<450 and guards[i]["margin_mm"]>0
    assert guards[i+1]["action"]=="clear"
    assert any(g["action"]=="stale" for g in guards)
    for j,g in enumerate(guards):
        if g["action"] in ("clear","stale"):
            assert z["moving_samples"][j]["motion"]["applied"]==r.ZERO
    native,_ = sample()
    assert r.first_tick(native)==i
    row,s = native["rows"][i],native["moving_samples"][i]
    for status in ("stale","no_fix"):
        assert r.detour(row,s["cmd"],dict(s["motion"]["guard"],action=status)) is None
    assert r.detour(row,s["cmd"],dict(s["motion"]["guard"],age_ms=450)) is None
    assert r.detour(row,dict(s["cmd"],action="stop"),s["motion"]["guard"]) is None


def test_release_uses_same_prefix_and_detects_altered_evidence():
    native,_ = sample()
    trial,_ = sample("tap")
    tick = r.first_tick(native)
    r.equal_start(native,trial,tick)
    fake = deepcopy(trial)
    fake["extra"][0]["image"] = "0"*64
    with pytest.raises(ValueError,match="front evidence"):
        r.equal_start(native,fake,tick)


def test_reserve_uses_only_information_before_the_reversal():
    ref,_ = sample("reserve",0.)
    assert turn.RESERVE==97.5
    start = ref["moving_samples"][3]["motion"]["guard"]
    assert start["action"]=="pause" and start["reserve_blocked"] and start["margin_mm"]<turn.RESERVE
    for angle in turn.ANGLES[1:]:
        z,k = sample("reserve",angle)
        r.qs.prefix(ref,z)
        with turn.world(angle,"reserve"):
            p.replay(z)


def test_screen_and_captured_files_exhaust_design():
    source = json.loads((q.ROOT/"release"/"summary.json").read_bytes())
    expected = {runs.key(k) for _,k in q.cases()}
    assert set(source["unchanged"]).isdisjoint(source["table"])
    assert set(source["unchanged"])|set(source["table"])==expected
    assert len(source["files"])==len(source["table"])*len(r.MODES)
    stress = json.loads((q.ROOT/"release"/"stress.json").read_bytes())
    assert stress["rollouts"]==math.prod(stress["shape"])
    assert stress["nominal"]==len(source["table"])*4
    assert stress["source"]==runs.digest(q.ROOT/"release"/"summary.json")
    assert max(stress["max_error"])<.002
