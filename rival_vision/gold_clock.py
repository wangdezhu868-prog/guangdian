"""Opt-in camera-only gold timing. No hardware, inference or external observations."""
from dataclasses import dataclass

from hardware_v3.field.session import STALE_NS, SKEW_NS
from strategy_v2.whole294_stream import check


@dataclass(frozen=True)
class CameraFix:
    time_s: float
    xy: tuple
    velocity: tuple
    first: bool


class GoldPending:
    """Use RivalTracker's split *output* contract inside the producer only.

    Its radar callback carries the result of the image tracker. We never
    publish a radar sample to SensorLoop. The entire pair travels together.
    """
    golden = False

    def __init__(self, tracker):
        self.tracker = tracker
        self.calls = []

    def camera(self, t, packet, other):
        check(not self.calls and other is None and "_camera_fix" not in packet,
              "expected a single fresh camera batch")
        self.calls.append((t, dict(packet, _camera_fix=None)))
        return True

    def radar(self, t, xy, velocity):
        group, packet = self.calls[0]
        check(packet["_camera_fix"] is None and 0 <= t <= group
              and group - t <= SKEW_NS / 1e9 + 1e-9, "invalid tracked exposure")
        packet["_camera_fix"] = CameraFix(t, xy, velocity, self.tracker.hits == 2)
        return True

    def deliver(self, loop):
        check(loop.golden and len(self.calls) == 1, "gold camera group required")
        check(loop.camera(*self.calls[0]), "repeated publication")


class GoldClock:
    """Scope the two adapters to a single WholePolicy.command on its consumer thread.

    The frozen golden wrapper forwards only XY, and its camera mode reuses
    old XY/V as another hit. Use the existing explicit XY/V input instead.
    Both inputs must originate in the same stamped image tracker output.
    """
    opponent_source = "camera"

    def __init__(self, sprint):
        check(sprint.opponent_source == "camera", "expected camera-only gold policy")
        self.sprint = sprint
        self.belief = sprint.belief
        self.model = sprint.opp_model
        self.last = None

    def decide(self, car, packet, **kwargs):
        check(car.golden and car.sprint is self.sprint and kwargs["camera_opponent_xy"] is None,
              "unexpected opponent source")
        now = kwargs["elapsed_s"]
        group = packet["time_s"]
        sample = packet.pop("_camera_fix")
        self.now, self.fresh = now, None
        if sample is not None:
            check(isinstance(sample, CameraFix) and 0 <= sample.time_s <= group <= now
                  and group - sample.time_s <= SKEW_NS / 1e9 + 1e-9, "invalid fix clock")
            age_ns = round((now - sample.time_s) * 1e9)
            if (kwargs["new_cam"] and age_ns < STALE_NS
                    and (self.last is None or sample.time_s > self.last)):
                self.fresh = sample

        # Preserve WholePolicy's normal outer handling, MultiBelief coverage,
        # ONNX state and route arbitration. No class or module-level patching.
        bot = self.sprint
        try:
            car.sprint = self
            bot.opponent_source = "tracker"
            bot.opp_model = self
            result = car.command(packet, **kwargs)
        finally:
            bot.opp_model = self.model
            bot.opponent_source = "camera"
            car.sprint = bot
        result["gold_clock"] = dict(
            used_s=None if self.fresh is None else self.fresh.time_s,
            last_age_ms=None if self.last is None else round((now - self.last) * 1000, 6))
        return result

    def command(self, packet, *, opponent_xy, opponent_vxy, **kwargs):
        """WholePolicy's sprint interface. Never accept unstamped inputs."""
        check(opponent_xy is None and opponent_vxy is None, "other source in camera-only gold")
        fix = self.fresh
        return self.sprint.command(packet, **kwargs,
            opponent_xy=None if fix is None else fix.xy,
            opponent_vxy=None if fix is None else fix.velocity)

    def update(self, car_v2, summary, dt_control):
        """Correct age before the skill features and PPO observation are built."""
        fix = self.fresh
        check((car_v2[6] > .5) == (fix is not None), "inconsistent camera hit")
        if fix is not None:
            # On track reacquisition the old velocity must not be blended in.
            if fix.first or self.last is None or round((fix.time_s-self.last)*1e9) >= 450_000_000:
                self.model.kinematics[0] = -1.
            self.last = fix.time_s
        post, kin = self.model.update(car_v2, summary, dt_control=dt_control)
        if self.last is not None:
            kin[4] = self.now - self.last
        return post, kin
