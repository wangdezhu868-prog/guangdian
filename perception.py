"""Synthetic, limited camera observations for offline policy stress tests (mm, seconds)."""

from dataclasses import dataclass
import math
import random
from types import SimpleNamespace

from vision.tracking import PieceMap


@dataclass(frozen=True)
class CameraModel:
    reach: float = 1350.0
    frame_rate: float = 5.0
    memory_s: float = 2.0
    position_sigma: float = 14.0
    pose_sigma: float = 12.0
    dropout: float = 0.09
    unknown_kind: float = 0.18
    unknown_team: float = 0.04
    # A fixed four-camera rig, each lens centered normal to its push face.
    face_fov_degrees: float = 84.0

    def __post_init__(self):
        if self.reach <= 0 or self.frame_rate <= 0 or self.memory_s < 0:
            raise ValueError("Camera reach and frame rate must be positive and memory nonnegative")
        if self.position_sigma < 0 or self.pose_sigma < 0 or not 0 < self.face_fov_degrees <= 180:
            raise ValueError("Invalid camera noise or field of view")
        if any(not 0 <= p <= 1 for p in (self.dropout, self.unknown_kind, self.unknown_team)):
            raise ValueError("Observation probabilities must be in [0, 1]")


def body_blocks_ray(x, y, tx, ty, body, half_width, half_height):
    """Intersect an open camera-to-target segment with the other car's box."""
    near, far = 0.0, 1.0
    for origin, delta, center, half_extent in (
        (x, tx - x, body.x, half_width), (y, ty - y, body.y, half_height)
    ):
        if abs(delta) < 1e-9:
            if abs(origin - center) > half_extent:
                return False
            continue
        t1, t2 = (center - half_extent - origin) / delta, (center + half_extent - origin) / delta
        near, far = max(near, min(t1, t2)), min(far, max(t1, t2))
        if near > far:
            return False
    return near < 1 and far > 0


class LocalObserver:
    """One observer per car and round. Match noisy centers across exposures."""

    def __init__(self, team, seed=0, model=None):
        self.team = team
        self.other = "white" if team == "red" else "red"
        self.model = model or CameraModel()
        self.random = random.Random(seed)
        self.tracker = PieceMap(ttl_s=self.model.memory_s)
        self.cars = {}
        self.last_frame = -math.inf
        self.next_frame = 0.0

    def _in_fov(self, car, x, y, config):
        dx, dy = x - car.x, y - car.y
        half_w, half_h = config.car_width / 2, config.car_height / 2
        if abs(dx) < half_w and abs(dy) < half_h:
            return False
        # Cast from the camera on each face, taking its outward normal as zero.
        tangent_limit = math.tan(math.radians(self.model.face_fov_degrees / 2))
        for forward, transverse in (
            (dx - half_w, dy), (-dx - half_w, dy),
            (dy - half_h, dx), (-dy - half_h, dx)
        ):
            if forward > 0 and abs(transverse) <= forward * tangent_limit:
                if math.hypot(forward, transverse) <= self.model.reach:
                    return True
        return False

    def _measure_car(self, car):
        jitter = self.model.pose_sigma
        return SimpleNamespace(x=car.x + self.random.gauss(0, jitter),
                               y=car.y + self.random.gauss(0, jitter), vx=car.vx, vy=car.vy)

    def observe(self, world):
        now = world.time
        if now < self.last_frame:
            self.tracker.clear()
            self.last_frame = -math.inf
            self.next_frame = now
        if now + 1e-8 >= self.next_frame:
            self._update(world)
            # Capture at the first physics tick after each nominal exposure,
            # without permanently rounding a 0.20 s frame period up to 0.30 s.
            periods = 1 + max(0, math.floor((now - self.next_frame + 1e-8) * self.model.frame_rate))
            self.next_frame += periods / self.model.frame_rate
        aged = [SimpleNamespace(**p) for p in self.tracker.snapshot(now=now)["pieces"]]
        return SimpleNamespace(config=world.config, time=now, cars=dict(self.cars),
                               pieces=aged, golden=world.golden, limit=world.limit, duration=world.limit)

    def _update(self, world):
        now, cfg, m, rnd = world.time, world.config, self.model, self.random
        own, opponent = world.cars[self.team], world.cars[self.other]
        self.last_frame = now
        self.cars = {self.team: self._measure_car(own)}
        if self._in_fov(own, opponent.x, opponent.y, cfg):
            self.cars[self.other] = self._measure_car(opponent)
        for car in self.cars.values():
            car.x = max(cfg.car_width / 2, min(3000 - cfg.car_width / 2, car.x))
            car.y = max(cfg.car_height / 2, min(2000 - cfg.car_height / 2, car.y))
        # The same pose error shifts all positions observed in this exposure.
        bias_x = self.cars[self.team].x - own.x
        bias_y = self.cars[self.team].y - own.y
        def visible(x, y):
            return self._in_fov(own, x, y, cfg) and not body_blocks_ray(
                own.x, own.y, x, y, opponent, cfg.car_width/2, cfg.car_height/2)
        observations = []
        for p in world.pieces:
            if not visible(p.x, p.y):
                continue
            if rnd.random() < m.dropout:
                continue
            team = p.team if rnd.random() >= m.unknown_team else "unknown"
            kind = p.kind if rnd.random() >= m.unknown_kind else "unknown"
            tc, kc = float(team != "unknown"), float(kind != "unknown")
            observations.append(dict(
                x=min(2966.5, max(33.5, p.x + bias_x + rnd.gauss(0, m.position_sigma))),
                y=min(1966.5, max(33.5, p.y + bias_y + rnd.gauss(0, m.position_sigma))),
                team=team, kind=kind, team_confidence=tc, kind_confidence=kc, confidence=min(tc, kc)))
        observations.sort(key=lambda p: (p["y"], p["x"]))
        for i, p in enumerate(observations):
            p["id"] = i + 1
        self.tracker.update({"frame":"field", "units":"mm", "pieces":observations}, now=now, visible=visible)
