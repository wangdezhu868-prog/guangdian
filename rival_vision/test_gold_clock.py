"""Opt-in timing contract. No camera, serial, external coordinates or GPU."""
import numpy as np
import pytest

from hardware_v3.rival.rig import ideal_calibrations, plane_to_pixel
from hardware_v3.rival.tracker import RivalTracker
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.portable_runtime import PhaseLivePolicy
from .closed_loop import Pending, Policy
from .gold_clock import GoldPending


class Bench:
    def __init__(self, timed=True):
        self.tracker = RivalTracker(ideal_calibrations(plane_z_mm=17.))
        self.car = PhaseLivePolicy("red", regular_model="v2_hysteresis",
                                   golden_model="v2_hysteresis")
        self.car.setting = "observe"
        self.loop = SensorLoop(Policy(self.car, timed_gold=timed))
        self.loop.reset(golden=True)
        self.seen = []
        self.car.sprint.action_filter = self.inspect
        self.timed = timed

    def inspect(self, car, summary, post, kin, t, skill, switch):
        self.seen.append((car.copy(), kin.copy()))
        return skill, switch

    def pair(self, t, x, *, later=.025, ready=.04, deliver=True):
        # A projected front-camera contact only. Rear sees no opponent.
        rows = []
        if x is not None:
            p = plane_to_pixel("front") @ [x, 0., 1.]
            rows.append(dict(time_s=t, camera="front", image_size_px=[320,192], confidence=.95,
                             contact_uv=(p[:2]/p[2]).tolist(), contact_type="center",
                             contact_confidence=.95))
        times = dict(front=t, rear=t+later)
        packet = dict(time_s=t+later, units="mm", frame="field", pieces=[], views=list(times))
        staged = GoldPending(self.tracker) if self.timed else Pending(True)
        fix = self.tracker.ingest(staged, rows, lambda _: (1500., 1000., 0.),
                                  t+ready, packet, view_times=times)
        if deliver:
            staged.deliver(self.loop)
        return fix, staged

    def tick(self, t):
        self.loop.pose(t, (1500.,1000.))
        cmd = self.loop.tick(t)
        assert "radar" not in self.loop.data
        assert self.car.sprint.opponent_source == "camera"
        return cmd


def test_skew_and_default_contract():
    for timed in (False, True):
        b = Bench(timed)
        assert b.pair(.1,700.)[0] is None
        b.tick(.16)
        fix, staged = b.pair(.25,730.,deliver=False)
        # Producer has a new fix, consumer has not received the batch yet.
        b.tick(.31)
        assert b.seen[-1][0][6] == 0.
        staged.deliver(b.loop)
        cmd = b.tick(.4)
        row, kin = b.seen[-1]
        if not timed:
            assert fix is None and row[6] == 0 and "gold_clock" not in cmd
            assert b.tracker.rejected["gold_unsynced"] == 1
            continue
        assert row[6] == 1 and fix.time_s == .25
        assert cmd["gold_clock"] == dict(used_s=.25,last_age_ms=150.)
        assert kin[4] == pytest.approx(.15)
        np.testing.assert_allclose(row[2:6], (*fix.xy,*fix.velocity), rtol=1e-6)
        assert b.loop.data["camera"][0] == pytest.approx(.275)
        with pytest.raises(ValueError, match="repeated publication"):
            staged.deliver(b.loop)


def test_variable_consumer_latency_and_loss_reacquisition():
    speeds = []
    for jitter in (0.,.09):
        b = Bench()
        for t, x in ((.1,700.),(.25,730.),(.4,780.)):
            fix, _ = b.pair(t,x)
            b.tick(t+.1+(jitter if t==.4 else 0.))
        row, kin = b.seen[-1]
        speeds.append(row[4:6])
        np.testing.assert_allclose(row[4:6], fix.velocity, rtol=1e-6)
        assert kin[4] == pytest.approx(.1+jitter)
        # Same frame remains in SensorLoop. No new evidence for either model.
        cmd = b.tick(.7)
        assert cmd["gold_clock"] == dict(used_s=None,last_age_ms=300.)
        row, kin = b.seen[-1]
        np.testing.assert_array_equal(row[2:7], [-1.,-1.,0.,0.,0.])
        assert kin[4] == pytest.approx(.3)
        assert b.pair(.8,None)[0] is None
        b.tick(.9)
        assert b.seen[-1][1][4] == pytest.approx(.5)
        assert b.pair(.95,820.)[0] is None
        b.tick(1.05)
        assert b.seen[-1][0][6] == 0.
        fix, _ = b.pair(1.1,780.)
        b.tick(1.2)
        row, kin = b.seen[-1]
        assert row[4] < 0 and fix.velocity[0] < 0
        np.testing.assert_allclose(kin[2:4], row[4:6], rtol=1e-6)
        b.loop.reset(golden=True)
        b.tracker.reset()
        b.pair(.1,None)
        assert b.tick(.2)["gold_clock"] == dict(used_s=None,last_age_ms=None)
    np.testing.assert_array_equal(*speeds)


def test_age_from_older_exposure_and_restore_after_failure():
    b = Bench()
    b.pair(.1,700.)
    b.tick(.16)
    b.pair(.25,730.)
    # Latest camera is only 275 ms old; the actual fix is already 300 ms old.
    assert b.tick(.55)["gold_clock"]["used_s"] is None
    assert b.seen[-1][0][6] == 0.
    bot, model = b.car.sprint, b.car.sprint.opp_model
    b.pair(.6,790.)
    def fail(*args):
        raise RuntimeError("controlled failure")
    bot.action_filter = fail
    with pytest.raises(RuntimeError,match="controlled failure"):
        b.tick(.7)
    assert b.car.sprint is bot and bot.opp_model is model and bot.opponent_source == "camera"
