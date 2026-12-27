"""Local observations only. Exercise both CPU backends without starting an arena."""
import numpy as np
import pytest
import torch

from strategy_v2.feint_plan import NAMES, POLICIES, STAGES, WIDTH, step


class Scene:
    """One planner slot, with scripted positions in the player's attacking frame."""

    def __init__(self, name, team=0):
        self.code = np.array([POLICIES.index(name)], np.int32)
        self.side = np.array([team], np.int32)
        self.ctx = np.zeros((1, 152), np.float32)
        self.now = np.array([[1., 4., .2, .7, .3, 0.]], np.float32)
        self.future = np.zeros((1, 6, 3, 5), np.float32)
        self.car = np.zeros((1, 7), np.float32)
        self.kin = np.zeros((1, 8), np.float32)
        self.sums = np.zeros((1, 16), np.float32)
        self.mem = np.zeros((1, WIDTH), np.float32)

    @property
    def state(self):
        return self.mem[0]

    def play(self, t, me, rival, y=1000., speed=0., age=0.):
        flipped = bool(self.side[0])
        self.kin[0, :5] = 3000. - rival if flipped else rival, y, -speed if flipped else speed, 0., age
        self.car[0] = 3000. - me if flipped else me, 1000., *self.kin[0, :4], 1.
        mode, flank = step(np, self.code, t, self.ctx, self.now, self.future,
                           self.car, self.kin, self.sums, self.side, self.mem)
        assert mode[0] >= 0
        return STAGES[int(self.state[0])], NAMES[mode[0]], int(flank[0])


@pytest.mark.parametrize("side", (0, 1))
@pytest.mark.parametrize("profile", ("draw", "read"))
def test_show_pull_cross_and_reseal(side, profile):
    s = Scene(profile, side)
    assert s.play(30., 1450., 2620., y=1200.) == ("show", "show", -1)
    # A short displacement alone is insufficient even at the gate.
    assert s.play(31., 1980., 2440., y=1200.) == ("pull", "pull", -1)
    assert s.play(31.3, 1800., 2150.) == ("switch", "switch", 1)
    assert s.play(31.6, 1900., 2140.) == ("switch", "switch", 1)
    assert s.state[6:12].tolist() == [1., 1., 0., 0., 1., 1.]
    assert s.state[14] == pytest.approx(31.3)
    assert s.play(32.8, 2010., 2600.)[:2] == ("recover", "return")
    assert s.play(34.9, 350., 2600.)[:2] == ("base", "free")
    assert s.play(36., 500., 2600.)[:2] == ("base", "free")


def test_sideways_opening_requires_exposed_lane():
    s = Scene("draw")
    assert s.play(30., 1400., 2500., y=850.) == ("show", "show", 1)
    assert s.play(31., 1650., 2490., y=1160.) == ("show", "show", 1)
    assert s.play(31.3, 1810., 2490., y=1400.) == ("switch", "switch", -1)


@pytest.mark.parametrize("side", (0, 1))
@pytest.mark.parametrize("profile", ("recall", "read"))
def test_recall_needs_direction_and_displacement_then_banks(side, profile):
    s = Scene(profile, side)
    assert s.play(30., 850., 1090.)[:2] == ("recall", "show")
    assert s.play(30.75, 1120., 1290., speed=400.)[0] == "recall"
    assert s.play(31.2, 1300., 1550., speed=-220.)[0] == "recall"
    s.ctx[0, [34, 35, 38]] = 1., 1., .3
    assert s.play(31.5, 1350., 1650., speed=280.)[:2] == ("cash", "deliver")
    assert s.state[8:13].tolist() == [1., 1., 1., 0., 1.]
    s.sums[0, :3] = 6., 2., 4.
    s.now[0, :4] = 6., 2., .8, .1
    assert s.play(35., 360., 2350.)[:2] == ("bank", "hold")
    assert s.state[15] == 1.
    s.sums.fill(0.)
    assert s.play(36., 360., 2240.)[:2] == ("bank", "hold")


@pytest.mark.parametrize("profile,ox,trial", [("draw", 2600., 6), ("recall", 1050., 8)])
def test_no_reply_converts_to_real_raid_and_suppresses_repeat(profile, ox, trial):
    s = Scene(profile)
    assert s.play(30., 1280., ox)[1] == "show"
    if profile == "draw":
        assert s.play(32., 2000., ox)[1] == "pull"
    assert s.play(34.5, 1980., ox)[:2] == ("raid", "raid")
    assert s.state[trial:trial + 2].tolist() == [1., 0.]
    assert s.play(41.6, 2300., ox)[0] == "recover"
    assert s.play(45., 330., ox)[0] == "base"
    assert s.play(54., 1120., ox)[:2] == ("raid", "raid")
    assert s.state[trial:trial + 2].tolist() == [1., 0.]
    assert s.state[10] == 2. and s.state[13] == 30.
    s.play(62., 2350., ox)
    s.play(65., 360., ox)
    assert s.play(80., 1280., ox)[0] == "base"


@pytest.mark.parametrize("initial,reply,scheduled", [(2600., 1920., "switch"), (1030., 1660., "cash")])
def test_blind_ignores_reply_but_retains_timed_branch(initial, reply, scheduled):
    s, control = Scene("blind"), Scene("blind")
    assert s.play(30., 1250., initial) == control.play(30., 1250., initial)
    assert s.play(31., 1500., reply, speed=390.) == control.play(31., 1500., initial)
    if scheduled == "switch":
        assert s.play(31.5, 2010., reply)[0] == control.play(31.5, 2010., initial)[0] == "pull"
    assert s.play(33., 1670., reply, speed=390.)[0] == control.play(33., 1670., initial)[0] == scheduled
    assert s.state[7] == s.state[9] == s.state[14] == 0.


def test_deadline_route_time_and_stale_observation():
    s = Scene("read")
    assert s.play(105., 1200., 2450., age=.5)[1] == "hold"
    assert s.state[10] == 0.
    assert s.play(107., 1200., 2450.)[:2] == ("raid", "raid")
    s.ctx[0, [52, 53, 56]] = 1., 1., .3
    s.ctx[0, [34, 35, 38]] = 1., 1., 1.2
    assert s.play(110., 2550., 2460.)[0] == "raid"
    # At expiry the long strip and slow clear cannot be completed in time.
    s.ctx[0, 56] = .95
    assert s.play(111., 2600., 2460.)[0] == "recover"
    assert Scene("draw").play(112., 1540., 2500.)[:2] == ("base", "free")
    assert Scene("late").play(82., 1540., 2500.)[:2] == ("base", "free")
    assert Scene("late").play(84., 1540., 2500.)[:2] == ("show", "show")


@pytest.mark.parametrize("favored,next_stage", [(4, "raid"), (5, "cash")])
def test_draw_refusal_uses_predicted_payoff_of_real_options(favored, next_stage):
    s = Scene("draw")
    s.ctx[0, [40, 41, 44]] = 1., 2., .4
    s.future[0, favored, 2, 2] = 1.
    assert s.play(30., 1300., 2600.)[0] == "show"
    assert s.play(31.5, 1990., 2600.)[0] == "pull"
    assert s.play(34., 1500., 2600.)[0] == next_stage


def test_reactive_defenders_pursue_or_hold_only_while_threatened():
    chase, guard = Scene("chase"), Scene("returner")
    assert chase.play(30., 330., 1000.)[:2] == ("screen", "screen")
    assert guard.play(30., 330., 1000.)[:2] == ("screen", "hold")
    assert chase.play(31., 600., 1520.)[1] == "pull"
    assert guard.play(31., 600., 1520.)[1] == "return"
    for s in (chase, guard):
        assert s.play(35., 540., 1670.)[:2] == ("base", "free")
        assert s.state[10] == 0.


def test_numpy_torch_cpu_trajectories_include_external_and_all_profiles():
    rng = np.random.default_rng(4905)
    ids = np.tile(np.arange(-1, len(POLICIES), dtype=np.int32), 4)
    n = len(ids)
    sides = np.arange(n, dtype=np.int32) % 2
    mem = np.zeros((n, WIDTH), np.float32)
    torch_mem = torch.zeros((n, WIDTH), dtype=torch.float32, device="cpu")
    for t in (10., 20., 20.75, 21.3, 22., 23.1, 25.5, 30., 40., 68., 83., 107., 111., 116.):
        ctx, now, future, car, kin, sums = (
            rng.random((n, *shape), dtype=np.float32)
            for shape in ((152,), (6,), (6, 3, 5), (7,), (8,), (16,)))
        now[:, :2] *= 8.
        car[:, :2] *= [3000., 2000.]
        kin[:, :2] *= [3000., 2000.]
        kin[:, 2] = kin[:, 2] * 1200. - 600.
        kin[:, 4] *= .55
        sums[:, :2] *= 9.
        sums[:, 2] = sums[:, 0] - sums[:, 1]
        args = (ctx, now, future, car, kin, sums, sides)
        mode, lane = step(np, ids, t, *args, mem)
        cpu = step(torch, torch.from_numpy(ids), t, *map(torch.from_numpy, args), torch_mem)
        assert np.all(mode[ids <= 0] == -1)
        np.testing.assert_array_equal(mode, cpu[0].numpy())
        np.testing.assert_array_equal(lane, cpu[1].numpy())
        np.testing.assert_allclose(mem, torch_mem.numpy(), atol=1.e-5, rtol=0.)
