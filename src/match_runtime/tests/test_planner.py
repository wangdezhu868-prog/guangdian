"""Deterministic CPU checks of the same planner used by the batched simulator."""
import numpy as np
import pytest

from src.match_runtime.planner import CENTER, NATIVE, PLATE, STATION, Planner, lane_candidates, lookup
from strategy_v2.mini_push import BLITZ
from strategy_v2.portable.skills import SkillLibraryCPU


def scene(side=0, y=1000.):
    sign = 1 - 2 * side
    car = np.array([1500., y, 1500.+1100.*sign, 1000., 0., 0., 1.], dtype="f4")
    kin = np.array([*car[2:6], 0., 0., 0., 0.], dtype="f4")
    name, xy, _ = lookup.bank()[0]
    assert name == "center"
    frame = np.full((32, 4), -1., dtype="f4")
    frame[:len(xy), :2] = xy
    frame[:len(xy), 0] = 1500. + sign * (xy[:, 0] - 1500.)
    frame[:len(xy), 2:] = side, 1.
    return car, kin, dict(frame=frame, fresh=True, native=(-.4 * sign, 0.))


def pieces(side):
    tracks = np.zeros((32, 9), dtype="f4")
    tracks[:, 4] = -1.
    tracks[7] = (1500., 1000., side, 1., 0., 1., 0., 1., 0.)
    summary = np.zeros(16, dtype="f4")
    summary[3:5] = 1.
    summary[10:16] = [.1, .2, .3, .4, .5, .6]
    return tracks, summary


def test_frozen_lookup_same_group_opposite_seats_and_zero_off_colour():
    assert lookup.TABLE.is_file() and len(lookup.bank()) == 13
    for side in (0, 1):
        car, _, kw = scene(side)
        visible = kw["frame"][:14]
        # Template centre projects ten pieces into goal along lane zero.
        assert lookup.query(car[0], side, visible) == (0, 14, 10, 10)
        visible[:, 2:] = 1-side, 10.
        assert lookup.query(car[0], side, visible) == (None, 14, 0, 0)
        visible[1, 2:] = side, 5.
        # Lane -2 takes this piece, whereas the centre lane misses it.
        assert lookup.query(car[0], side, visible[::-1]) == (-2, 14, 5, 0)
        visible[1, 3] = -1.
        assert lookup.query(car[0], side, visible) == (None, 14, 0, 0)


def test_shared_batch_gates_new_lanes_and_does_not_mutate_inputs():
    sides = [0, 1, 0, 0, 0, 0]
    rows = [scene(s) for s in sides]
    cars = np.stack([r[0] for r in rows])
    cmd = np.stack([r[2]["native"] for r in rows])
    frames = np.stack([r[2]["frame"] for r in rows])
    cmd[4, 0] *= -1
    cars[5, 6] = 0.
    saved = frames.copy()
    y, n = lane_candidates(cars, cmd, frames, sides, [1, 1, 0, 1, 1, 1], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(frames, saved)
    assert y[0] == y[1] and n[0] == n[1] and n[0] >= 2
    assert np.isnan(y[2:]).all() and not n[2:].any()
    for i in (0, 1):
        car, kin, kw = rows[i]
        b = Planner(i).special(car, kin, 0., **kw)
        assert b.matched == n[i] and b.routes[PLATE, 0, 1] == y[i]


@pytest.mark.parametrize("side", [0, 1])
def test_full_and_reduced_share_special_candidates_and_approach_switch(side):
    car, kin, kw = scene(side, 1080.)
    a, b = Planner(side), Planner(side)
    spec = a.special(car, kin, 0., **kw)
    full = b.evaluate(car, *pieces(side), kin, 0., **kw)
    assert spec.mask[PLATE:].all() and not spec.mask[:PLATE].any()
    for field in ("mask", "routes", "scores", "push_phase", "aff"):
        np.testing.assert_array_equal(getattr(spec, field)[PLATE:], getattr(full, field)[PLATE:])
    assert spec.routes[CENTER, -1, 0] == (510., 2490.)[side]
    assert spec.routes[STATION, -1, 0] == (640., 2360.)[side]
    first = a.execute(CENTER)
    assert first == b.execute(CENTER) and first.switched and not first.pushing
    assert first.vx_m_s == 0 and first.vy_m_s < 0
    a.special(car, kin, .15)
    assert a.can_switch(STATION)
    r = a.execute(STATION)
    assert r.switched and r.active_skill == STATION and r.vx_m_s * (1-2*side) < 0
    car[2], kin[0] = [1000., 2000.][side], [1000., 2000.][side]
    assert not a.special(car, kin, .3, **kw).mask[STATION]
    assert a.execute(STATION).active_skill == NATIVE


@pytest.mark.parametrize("side", [0, 1])
def test_committed_lane_keeps_face_during_push_and_expires_by_exposure(side):
    p = Planner(side)
    car, kin, kw = scene(side)
    p.special(car, kin, 0., **kw)
    selected = p.execute(CENTER)
    assert selected.pushing and selected.vx_m_s * (1 - 2*side) < 0
    kw["fresh"] = False  # camera value stays high, but exposure is held
    b = p.special(car, kin, np.float32(.30), **kw)
    assert b.mask[CENTER] and not b.mask[PLATE] and not p.can_switch(STATION)
    held = p.execute(STATION)
    assert held.protected and held.active_skill == CENTER and not held.switched
    assert held.vx_m_s == selected.vx_m_s
    b = p.special(car, kin, .301, **kw)
    assert not b.mask[CENTER] and not p.pushing
    assert p.execute(CENTER).active_skill == NATIVE


@pytest.mark.parametrize("release", [dict(loaded=False), dict(target_valid=False)])
def test_release_only_after_empty_face_or_invalid_target(release):
    car, kin, kw = scene()
    for action in (PLATE, NATIVE):
        p = Planner(0)
        p.special(car, kin, 0., native_push=action == NATIVE, **kw)
        assert p.execute(action).pushing
        p.special(car, kin, .15, native_push=True, native=dict(vx_m_s=-.2, vy_m_s=.05))
        assert not p.can_switch(STATION)
        result = p.execute(STATION)
        assert result.protected and result.requested_skill == STATION
        if action == NATIVE:
            assert (result.vx_m_s, result.vy_m_s) == (-.2, .05)
        p.special(car, kin, .30, native_push=True, **release)
        assert p.can_switch(STATION)
        assert p.execute(STATION).active_skill == STATION


def test_recent_rival_veto_ends_push_and_no_fresh_lane_when_arrived():
    car, kin, kw = scene()
    p = Planner(0)
    p.special(car, kin, 0., **kw)
    assert p.execute(CENTER).pushing
    car[2] = kin[0] = 1150.
    assert not p.special(car, kin, .15, **kw).mask[CENTER]
    assert p.execute(NATIVE).switched
    car, kin, kw = scene()
    p.special(car, kin, .30, **kw)
    p.execute(CENTER)
    car[0] = 510.
    assert not p.special(car, kin, .45, **kw).mask[CENTER]
    assert p.execute(NATIVE).switched


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("opponent_x,insert", [(850., True), (1400., False)])
def test_gold_supplement_only_relaxes_distant_push(side, opponent_x, insert):
    car, kin, kw = scene(side)
    car[0] = (2200., 800.)[side]
    car[2] = kin[0] = (opponent_x, 3000.-opponent_x)[side]
    tr, su = pieces(side)
    stock = SkillLibraryCPU(side)
    stock.evaluate(car, tr, su, kin, 0., True)
    assert not stock.best_aff[BLITZ, 0]
    p = Planner(side)
    b = p.evaluate(car, tr, su, kin, 0., golden=True, **kw)
    assert b.inserted == bool(b.mask[BLITZ]) == insert
    assert not b.mask[PLATE] and not b.mask[CENTER]
    if insert:
        assert b.push_phase[BLITZ] == 3
        r = p.execute(BLITZ)
        assert r.active_skill == BLITZ and r.switched and not r.pushing
        assert p.skills.exec_skill == BLITZ
        # Follow the actual entry waypoints. Requesting a new skill on
        # arrival at the push point must see the impending push immediately.
        for k in range(3):
            car[:2] = b.routes[BLITZ, k]
            p.special(car, kin, .15 * (k + 1), golden=True)
            if p.pushing:
                break
            p.execute(BLITZ)
        assert p.pushing
        assert p.execute(NATIVE).protected


def test_clock_reset_and_fallback_require_a_new_evaluation():
    car, kin, kw = scene()
    p = Planner(0)
    with pytest.raises(RuntimeError):
        p.execute(NATIVE)
    p.special(car, kin, 1., native=(.1, 0.))
    assert p.execute(CENTER).reason == "unavailable"
    with pytest.raises(RuntimeError):
        p.execute(NATIVE)
    with pytest.raises(ValueError):
        p.special(car, kin, .5)
    p.reset()
    assert not p.special(car, kin, 0., **dict(kw, fresh=False)).mask[PLATE]
    with pytest.raises(ValueError):
        p.execute(-1)


@pytest.mark.parametrize("side", [0, 1])
def test_return_x_to_gold_commits_the_requested_route_on_this_tick(side):
    p = Planner(side)
    car, kin, _ = scene(side)
    car[0] = (2200., 800.)[side]
    car[2:4] = kin[:2] = -1.
    car[6], kin[4] = 0., 99.
    tr, su = pieces(side)
    b = p.evaluate(car, tr, su, kin, 0., golden=True)
    assert b.mask[0] and b.mask[BLITZ]
    first = p.execute(0)
    assert first.active_skill == 0 and not first.pushing
    before = p.skills.exec_route.copy()
    # A fresh sighting only blocks the far strip. The first approach is
    # still in progress, but the policy can choose the relaxed gold route.
    car[2] = kin[0] = (850., 2150.)[side]
    car[3] = kin[1] = 1000.
    car[6], kin[4] = 1., 0.
    b = p.evaluate(car, tr, su, kin, .15, golden=True)
    assert b.inserted and p.can_switch(BLITZ)
    request = p.execute(BLITZ)
    assert request.switched and p.skills.exec_skill == request.active_skill == BLITZ
    np.testing.assert_array_equal(p.skills.exec_route, b.routes[BLITZ])
    assert not np.array_equal(p.skills.exec_route, before)
    assert p.skills.exec_meta[0] == np.float32(.15)
