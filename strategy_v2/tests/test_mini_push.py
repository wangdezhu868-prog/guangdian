"""Cross-check the optional NumPy supplement against the actual mode-2 kernels."""
import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_push_gen
from strategy_v2.mini_plan_kernel import merge
from strategy_v2.mini_plan_warp import plans
from strategy_v2.mini_push import BLITZ, PushSkillLibraryCPU, improves
from strategy_v2.mini_push_candidates import blocked_push
from strategy_v2.portable.belief import BELIEF_DIM, BELIEF_SLOTS, SUMMARY_DIM
from strategy_v2.portable.skills import N_SKILLS, SkillLibraryCPU
from strategy_v2.skills import SkillLibraryGPU


def test_generated_supplement_and_inherited_execution():
    assert mini_push_gen.generated() == mini_push_gen.TARGET.read_text(encoding="utf8")
    assert PushSkillLibraryCPU.execute is SkillLibraryCPU.execute
    old = np.float32(4.)
    edge = old + np.float32(1.e-4)
    assert not improves(old, old)
    assert not improves(edge, old)
    assert improves(np.nextafter(edge, np.float32(5.)), old)


def scene(side, me, pieces, opp, age=0.):
    def point(p):
        if p is None:
            return -1., -1.
        x, y = p
        return (3000 - x, 2000 - y) if side else (x, y)

    car = np.array([*point(me), *point(opp), 0., 0., float(opp is not None)], dtype="f4")
    tracks = np.zeros((BELIEF_SLOTS, BELIEF_DIM), dtype="f4")
    tracks[:, 4] = -1.
    for j, p in enumerate(pieces):
        tracks[7 + 10 * j] = (*point(p), side, 1., 0., 1., 0., 1., 0.)
    summary = np.zeros(SUMMARY_DIM, dtype="f4")
    summary[3:5] = len(pieces)
    summary[10:16] = [.1, .2, .3, .4, .5, .6]
    kin = np.array([*point(opp), 0., 0., age if opp else 99., 0., 0., 0.], dtype="f4")
    return car, tracks, summary, kin


def warp_reference(side, inputs, now):
    # Worlds 0, 1, 2 use the stock, veto-checking and push modes respectively.
    n = 3
    wp.init()
    with wp.ScopedDevice("cpu"):
        cars, tracks, summary, kin = [
            wp.array(np.tile(x, (n, 2) + (1,) * x.ndim), dtype=float) for x in inputs]
        seat = wp.full(n, side, dtype=int)
        active = wp.full(n, 1, dtype=int)
        tick = wp.full(n, round(now / .005), dtype=int)
        ref = SkillLibraryGPU(n, device="cpu")
        ref.evaluate(cars, tracks, summary, kin, tick, active, golden=True)
        scores = wp.zeros((n, 64), dtype=float)
        routes = wp.zeros((n, 64, 12), dtype=float)
        features = wp.zeros((n, 64, 6), dtype=float)
        phases = wp.zeros((n, 64), dtype=int)
        wp.launch(plans, (n, 64), [1, seat, cars, tracks, summary, kin, tick, active,
                                    scores, routes, features, phases])
        stats = wp.zeros((n, 8), dtype=int)
        trace = wp.zeros((1, 1, 30), dtype=float)
        wp.launch(merge, n, [0, 1, seat, active, cars, kin, ref.cand_score, scores, routes,
                             features, ref.best_score, ref.best_aff, ref.best_route,
                             ref.best_pphase, stats, trace])
        assert not stats.numpy()[:, 0].any()
        return (bool(stats.numpy()[2, 3]), ref.best_score.numpy()[:, side, BLITZ].copy(),
                ref.best_aff.numpy()[:, side, BLITZ].copy(),
                ref.best_route.numpy()[:, side, BLITZ].copy().reshape(n, 6, 2),
                ref.best_pphase.numpy()[:, side, BLITZ].copy())


SINGLE = [(1500, 1000)]
TWO = [(1500, 800), (1500, 1200)]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("me,pieces,opp,age,now,stock_ok,insert", [
    ((2200, 1000), SINGLE, (850, 1000), 0., 0., False, True),
    ((2200, 1000), SINGLE, (850, 1314), 0., 0., False, True),
    ((2200, 1000), SINGLE, (850, 1315), 0., 0., True, False),
    ((2200, 1000), SINGLE, (1396, 1000), 0., 0., False, True),
    ((2200, 1000), SINGLE, (1400, 1000), 0., 0., False, False),
    ((2500, 1000), SINGLE, (2100, 1000), 0., 0., False, False),
    ((2200, 1000), SINGLE, (850, 1000), 2., 0., True, False),
    ((2200, 1000), SINGLE, (850, 1000), 0., 59.1, False, False),
    ((2200, 1000), SINGLE, None, 99., 0., True, False),
    ((2200, 800), TWO, (850, 1200), 0., 0., True, False),
    ((2200, 1200), TWO, (850, 1200), 0., 0., True, True),
    ((1450, 1000), [(190, 674)], (190, 850), 0., 0., False, True),
    ((1450, 1000), [(190, 700)], None, 99., 0., False, False),
])
def test_only_push_veto_changes(side, me, pieces, opp, age, now, stock_ok, insert):
    inputs = scene(side, me, pieces, opp, age)
    before = [x.copy() for x in inputs]
    stock, probe = SkillLibraryCPU(side), PushSkillLibraryCPU(side)
    stock.evaluate(*inputs, now, golden=True)
    score, aff = probe.evaluate(*inputs, now, golden=True)
    assert bool(stock.best_aff[BLITZ, 0]) == stock_ok
    assert probe.inserted == insert
    assert score is probe.best_score and aff is probe.best_aff
    if pieces == TWO:
        # An actually blocked alternative exists even when the stock route wins.
        proposal = blocked_push(side, *inputs, now)
        assert proposal is not None
        assert improves(proposal[0], stock.best_score[BLITZ]) == insert
    for x, original in zip(inputs, before):
        np.testing.assert_array_equal(x, original)
    for key in ("best_score", "best_aff", "best_route", "best_pphase"):
        unaffected = [s for s in range(N_SKILLS) if not insert or s != BLITZ]
        np.testing.assert_array_equal(getattr(probe, key)[unaffected],
                                      getattr(stock, key)[unaffected])

    changed, scores, features, routes, phases = warp_reference(side, inputs, now)
    assert changed == insert
    for i, evaluator in ((0, stock), (2, probe)):
        np.testing.assert_allclose(evaluator.best_aff[BLITZ], features[i], atol=1e-5, rtol=1e-5)
        if features[i, 0] > .5:
            assert evaluator.best_score[BLITZ] == pytest.approx(scores[i], abs=1e-5)
            np.testing.assert_allclose(evaluator.best_route[BLITZ], routes[i], atol=1e-4, rtol=0.)
            assert evaluator.best_pphase[BLITZ] == phases[i] == 3
    if insert:
        assert probe.best_aff[BLITZ, 5] > 0.


@pytest.mark.parametrize("side", [0, 1])
def test_nearby_execution_still_sidesteps_and_no_override_outside_gold(side):
    inputs = scene(side, (1715, 1000), SINGLE, (1300, 1000))
    car, _, _, kin = inputs
    probe = PushSkillLibraryCPU(side)
    probe.evaluate(*inputs, 0., golden=True)
    assert probe.inserted
    assert probe.best_aff[BLITZ, 5] == 1.
    vx, vy = probe.execute(car, kin, 0., BLITZ, True)
    assert vx == 0. and abs(vy) == pytest.approx(.38)
    assert probe.exec_meta[1] == pytest.approx(.45)
    probe.reset()
    assert not probe.inserted and probe.exec_skill == -1
    probe.evaluate(*inputs, 0., golden=False)
    assert not probe.inserted and probe.best_aff[BLITZ, 0] == 0.


def test_portable_camera_command_uses_supplement_only_if_selected():
    from strategy_v2.portable_runtime import PortableLivePolicy

    packet = dict(units="mm", frame="field", time_s=0.,
                  pieces=[dict(x=1500., y=1000., team="red", value=1)])
    raw = PortableLivePolicy("red", opponent_source="camera")
    trial = PortableLivePolicy("red", opponent_source="camera")
    trial.skills = PushSkillLibraryCPU(trial.side)
    for bot in (raw, trial):
        bot.reset(golden=True)
        bot.command(packet, own_xy=(2200., 1000.), opponent_xy=(850., 1000.), elapsed_s=0.)
    assert type(raw.skills) is SkillLibraryCPU
    np.testing.assert_array_equal(raw.belief.tracks, trial.belief.tracks)
    np.testing.assert_array_equal(raw.opp_model.kinematics, trial.opp_model.kinematics)
    assert not raw.skills.best_aff[BLITZ, 0] and trial.skills.inserted
