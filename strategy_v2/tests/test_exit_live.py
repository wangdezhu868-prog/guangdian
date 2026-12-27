"""Portable guard decisions and motion compared with the source CUDA kernels."""
from pathlib import Path

import numpy as np
import pytest

from strategy_v2.exit_gates import FEATURES, STEPS, TIMES
from strategy_v2.exit_live import DynamicLivePolicy, _GuardHistory, _raid
from strategy_v2.portable.skills import SkillLibraryCPU
from strategy_v2.portable_runtime import PhaseLivePolicy


RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = dict(regular_model=RESULTS / "psro_league/br_round_2/policy_best.onnx",
              golden_model=RESULTS / "ppo_generalist/policy_best.onnx")
EMPTY = {"units": "mm", "frame": "field", "pieces": []}
HOME = (420., 1000.)
RIVAL = (1550., 600.)


def _piece(team):
    x = 215. if team == "red" else 2785.
    return dict(EMPTY, pieces=[dict(x=x, y=1000., team=team, value=10)])


def _without_latency(result):
    return {k: v for k, v in result.items() if k != "latency_ms"}


@pytest.mark.parametrize("team", ["red", "white"])
def test_irreversible_release_replaces_old_route_and_resets(team):
    bot = DynamicLivePolicy(team, gate="timer90", **MODELS)
    enemy = "white" if team == "red" else "red"
    own = HOME if team == "red" else (2580., 1000.)
    sign = 1 if team == "red" else -1
    assert bot.command(_piece(team), own_xy=own, elapsed_s=19.95)["action"] != "hold_goal"
    assert bot.command(_piece(team), own_xy=own, elapsed_s=20.1)["action"] == "hold_goal"
    assert bot.command(EMPTY, own_xy=own, elapsed_s=89.85)["action"] == "hold_goal"
    skills = bot.regular.skills
    skills.exec_skill, skills.exec_phase, skills.exec_meta[1] = 3, 1, 119.
    out = bot.command(EMPTY, own_xy=own, elapsed_s=90., tracker_opponent_xy=RIVAL)
    assert out["action"] == "active_recon_raid" and out["raid_since_s"] == 90.
    assert out["vx_m_s"] * sign > 0 and out["vy_m_s"] == 0
    route = skills.exec_route.copy()
    if team == "white":
        route[:, 0] = 3000. - route[:, 0]
    np.testing.assert_array_equal(route[:3], [[700., 1000.], [700., 1460.], [2800., 1460.]])
    recon_commits = skills.skill_usage[8]
    out = bot.command(_piece(team), own_xy=own, elapsed_s=90.15)
    assert out["action"] == "active_recon_raid" and skills.skill_usage[8] == recon_commits
    # A real positive clear should preempt recon, then complete without recommits.
    out = bot.command(_piece(enemy), own_xy=own, elapsed_s=90.3)
    assert out["action"] == "exile_clear"
    commits = skills.skill_usage[3]
    out = bot.command(_piece(enemy), own_xy=own, elapsed_s=90.45)
    assert out["action"] == "exile_clear" and skills.skill_usage[3] == commits
    assert bot.command({}, own_xy=None, elapsed_s=120.)["action"] == "stop"
    assert bot.command({}, own_xy=None, elapsed_s=91.)["action"] == "stop"
    bot.reset(golden=True)
    reference = PhaseLivePolicy(team, **MODELS)
    reference.reset(golden=True)
    for t in (0., .15, 59.85, 60.):
        kwargs = dict(own_xy=own, elapsed_s=t, tracker_opponent_xy=RIVAL)
        actual = bot.command(_piece(team), **kwargs)
        assert _without_latency(actual) == _without_latency(reference.command(_piece(team), **kwargs))
    bot.reset()
    assert bot.hold_since is bot.raid_since is bot._history is None
    assert bot.command(_piece(team), own_xy=own, elapsed_s=21.)["action"] == "hold_goal"
    assert bot.command(EMPTY, own_xy=own, elapsed_s=90., tracker_opponent_xy=RIVAL)["raid_since_s"] == 90.


@pytest.mark.parametrize("time", TIMES)
def test_each_window_uses_match_clock_and_skips_missed_packets(time):
    bot = DynamicLivePolicy("red", gate=f"timer{time:g}", **MODELS)
    for actual, expected in [(time - .001, False), (time, True), (time + .1, True), (time + .15, False)]:
        bot.reset()
        bot.command(_piece("red"), own_xy=HOME, elapsed_s=21.)
        out = bot.command(EMPTY, own_xy=HOME, elapsed_s=actual, tracker_opponent_xy=RIVAL)
        assert ("raid_since_s" in out) == expected


def test_fresh_track_and_minimum_guard_duration_required():
    bot = DynamicLivePolicy("red", gate="timer90", **MODELS)
    bot.command(_piece("red"), own_xy=HOME, elapsed_s=88.65)
    assert bot.command(EMPTY, own_xy=HOME, elapsed_s=90., tracker_opponent_xy=RIVAL)["action"] == "hold_goal"
    bot.reset()
    bot.command(_piece("red"), own_xy=HOME, elapsed_s=88.5)
    bot.command(EMPTY, own_xy=HOME, elapsed_s=89.55, tracker_opponent_xy=RIVAL)
    assert bot.command(EMPTY, own_xy=HOME, elapsed_s=90.)["action"] == "hold_goal"
    # The late sample cannot retroactively change this control tick's decision.
    out = bot.command(EMPTY, own_xy=HOME, elapsed_s=90.05, tracker_opponent_xy=RIVAL)
    assert out["action"] == "hold_goal"
    bot.reset()
    bot.command(_piece("red"), own_xy=HOME, elapsed_s=88.5)
    bot.command(EMPTY, own_xy=HOME, elapsed_s=89.7, tracker_opponent_xy=RIVAL)
    assert bot.command(EMPTY, own_xy=HOME, elapsed_s=90.)["raid_since_s"] == 90.


def test_default_guard_and_invalid_configuration():
    bot = DynamicLivePolicy("red", **MODELS)
    reference = PhaseLivePolicy("red", bank_threshold=4, bank_after_s=20., **MODELS)
    for t in (1., 20.1, *TIMES, 119.85, 120.):
        kwargs = dict(own_xy=HOME, elapsed_s=t, tracker_opponent_xy=RIVAL)
        actual = bot.command(_piece("red"), **kwargs)
        assert _without_latency(actual) == _without_latency(reference.command(_piece("red"), **kwargs))
    for gate in ("invalid", "logistic", "tree"):
        with pytest.raises(ValueError):
            DynamicLivePolicy("red", gate=gate, **MODELS)


@pytest.mark.parametrize("gate", ["logistic", "tree", "lsm", "logistic_safe", "tree_safe", "lsm_safe"])
def test_learned_gate_can_defer_until_rival_retreats(gate):
    # All three toy models use only the mirror-normalized rival position.
    pos = FEATURES.index("rival_x")
    linear = dict(weights=[4. if i == pos else 0. for i in range(len(FEATURES))], bias=-2.)
    tree = dict(features=[pos] * 3, thresholds=[.5] * 3, exits=[0, 0, 1, 1])
    params = dict(features=list(FEATURES), logistic=linear, tree=tree, times=list(TIMES),
                  lsm=[linear] * len(TIMES))
    bot = DynamicLivePolicy("red", gate=gate, weights=params, **MODELS)
    bot.command(_piece("red"), own_xy=HOME, elapsed_s=21.)
    for t, x in [(90., 900.), (99., 2650.)]:
        out = bot.command(EMPTY, own_xy=HOME, elapsed_s=t, tracker_opponent_xy=(x, 750.))
        assert out["action"] == ("hold_goal" if t == 90. else "active_recon_raid")
    assert bot.raid_since == 99.


def test_observation_and_raid_match_cuda_without_physics():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("Direct kernel comparison requires CUDA")
    from strategy_v2 import exit_control as gpu
    assert (FEATURES, STEPS, TIMES) == (gpu.FEATURES, gpu.STEPS, gpu.TIMES)
    with wp.ScopedDevice("cuda:0"):
        cars = np.zeros((2, 2, 7), np.float32)
        sums = np.zeros((2, 2, 16), np.float32)
        post = np.full((2, 2, 6), 1. / 6., np.float32)
        kin = np.zeros((2, 2, 8), np.float32)
        holding = np.zeros((2, 2, 4), np.float32)
        holding[:, :, :2] = (1., 88.5)
        mem = wp.zeros((2, 12), dtype=float)
        x = wp.zeros((2, len(FEATURES)), dtype=float)
        valid = wp.zeros(2, dtype=int)
        history = []
        # Repeated entries, a temporarily stale observation and a tracked return.
        for i, ox in enumerate([2400, 2400, 2050, 2500, 1500, 750, 750, 1400, 2690, 2690]):
            now = 88.65 + i * .15
            sums[:, :, 0], sums[:, :, 1], sums[:, :, 9] = 7. - .1*i, 6., 4.
            for s in (0, 1):
                cars[s, s, :2] = (420 + i if not s else 2580 - i, 1000 + i)
                kin[s, s, :5] = (ox if not s else 3000 - ox, 650, 270 if not s else -270,
                                  130, .45 if i == 5 else 0.)
                kin[s, s, 7] = .27
                if i == 0:
                    history.append(_GuardHistory(sums[s, s, 0], *cars[s, s, :2]))
            wp.launch(gpu._observe, 2, [wp.array(a, dtype=float) for a in (cars, kin, sums, post, holding)]
                      + [wp.full(2, 1, dtype=int), now, mem, x, valid])
            for s in (0, 1):
                row, allowed = history[s].observe(s, cars[s, s], sums[s, s], post[s, s], kin[s, s], now, 88.5)
                np.testing.assert_allclose(row, x.numpy()[s], atol=2.e-6)
                assert allowed == bool(valid.numpy()[s])
        assert history[0].away_visits == history[0].return_runs == 2
        assert history[0].home_visits == 1

        for depth, y, net in [(420, 1000, -1.), (1000, 700, 0.), (2800, 540, 0.), (2700, 880, 2.)]:
            aff = np.zeros((2, 2, 12, 6), np.float32)
            aff[:, :, 3, :2] = (1., net)
            for s in (0, 1):
                cars[s, s, :2] = (depth if not s else 3000-depth, y)
            route = wp.zeros((2, 2, 12, 12), dtype=float)
            chosen = wp.zeros((2, 2), dtype=int)
            switch = wp.zeros((2, 2), dtype=int)
            affordance = wp.array(aff, dtype=float)
            wp.launch(gpu._raid, 2, [
                wp.array(cars, dtype=float), wp.array(kin, dtype=float), 90., 1, valid,
                wp.array(holding, dtype=float), wp.zeros((2, 3), dtype=int),
                wp.full((2, 2), 3, dtype=int), wp.zeros((2, 2), dtype=int),
                wp.full((2, 2, 6), 119., dtype=float), affordance, route,
                wp.zeros((2, 2, 12), dtype=int), chosen, switch])
            for s in (0, 1):
                skills = SkillLibraryCPU(s)
                skills.best_aff[:] = aff[s, s]
                choice = _raid(skills, cars[s, s], kin[s, s], 90., release=True)
                assert choice == (chosen.numpy()[s, s], bool(switch.numpy()[s, s]))
                np.testing.assert_array_equal(skills.best_route[8].ravel(), route.numpy()[s, s, 8])
                np.testing.assert_allclose(skills.best_aff[8], affordance.numpy()[s, s, 8], atol=1.e-6)
