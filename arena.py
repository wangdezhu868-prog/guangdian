"""Fixed-heading 2-D match simulator. Coordinates and velocities are mm and mm/s.

The y axis points down. The four push plates form the boundary of the car's
axis-aligned rectangle. Pieces move only on contact (quasistatic dry sliding).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, hypot, isfinite, sqrt
import random

import numpy as np

try:
    from numba import njit
except ImportError:  # Reference implementation for hosts without the accelerator.
    def njit(**_options):
        return lambda fn: fn


WIDTH, HEIGHT = 3000.0, 2000.0
RADIUS = 33.5
GOALS = {"red": (0.0, 700.0, 400.0, 1300.0),
         "white": (2600.0, 700.0, 3000.0, 1300.0)}
# Figure 1 labels the start boxes 300 x 300. Their ~50 mm wall clearance
# is read from the drawing, which has no dimension for this offset.
STARTS = {"red": (200.0, 1800.0), "white": (2800.0, 200.0)}
VALUES = {"king": 10, "rook": 5, "horse": 3, "cannon": 3,
          "elephant": 2, "advisor": 2, "pawn": 1}
COUNTS = {"king": 1, "rook": 2, "horse": 2, "cannon": 2,
          "elephant": 2, "advisor": 2, "pawn": 5}
TEAMS = ("red", "white")


@dataclass(frozen=True)
class Config:
    car_width: float = 240.0
    car_height: float = 240.0   # Plan view dimensions along x and y, respectively.
    max_speed: float = 650.0
    max_accel: float = 1800.0
    dt: float = 0.15
    max_travel: float = 17.0   # Maximum mm per collision substep.
    solver_iterations: int = 14
    mutual_stall_seconds: float = 2.5   # Proxy for a referee's decision to resume.

    def __post_init__(self):
        for v in (self.car_width, self.car_height, self.max_speed, self.max_accel,
                  self.dt, self.max_travel, self.mutual_stall_seconds):
            if not isfinite(v) or v <= 0:
                raise ValueError("All dynamics and timing parameters must be positive and finite")
        if max(self.car_width, self.car_height) > 300 or self.max_travel > RADIUS:
            raise ValueError("Car dimensions exceed 300 mm or collision substep exceeds piece radius")
        if not isinstance(self.solver_iterations, int) or self.solver_iterations < 1:
            raise ValueError("solver_iterations must be a positive integer")


@dataclass
class Piece:
    id: int
    team: str
    kind: str
    x: float
    y: float
    grounded: bool = True

    @property
    def value(self):
        return VALUES[self.kind]


@dataclass
class Car:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


def in_goal(x: float, y: float, team: str) -> bool:
    """Line contact, including exact tangency, is outside for scoring."""
    left, top, right, bottom = GOALS[team]
    return (left + RADIUS < x < right - RADIUS and
            top + RADIUS < y < bottom - RADIUS)


def _scatter(seed, mirror):
    rng = random.Random(seed)
    deck = [(team, kind) for team in TEAMS for kind, count in COUNTS.items()
            for _ in range(count)]
    rng.shuffle(deck)
    pieces = []
    for i, (team, kind) in enumerate(deck):
        for _ in range(10000):
            x = rng.uniform(1200 + RADIUS, 1800 - RADIUS)
            y = rng.uniform(700 + RADIUS, 1300 - RADIUS)
            if all((x - p.x)**2 + (y - p.y)**2 >= (2 * RADIUS)**2 for p in pieces):
                break
        else:
            # Extremely unlikely random sequential packing dead end: draw a new legal board.
            return _scatter(rng.randrange(2**63), mirror)
        pieces.append(Piece(i, team, kind, x, y))
    if mirror:
        for p in pieces:
            p.team = "white" if p.team == "red" else "red"
            p.x, p.y = WIDTH - p.x, HEIGHT - p.y
    return pieces


@njit(cache=True)
def _clip(v, lo, hi):
    return max(lo, min(hi, v))


@njit(cache=True)
def _disk_rect(x, y, cx, cy, hx, hy):
    """Minimum translation from a solid rectangle to the exterior of its round offset."""
    dx, dy = x - cx, y - cy
    if abs(dx) >= hx + RADIUS or abs(dy) >= hy + RADIUS:
        return 0.0, 0.0
    ex, ey = dx - _clip(dx, -hx, hx), dy - _clip(dy, -hy, hy)
    dist2 = ex * ex + ey * ey
    if dist2 >= RADIUS * RADIUS:
        return 0.0, 0.0
    if dist2 > 1e-12:
        scale = RADIUS / sqrt(dist2) - 1.0
        return ex * scale, ey * scale
    if hx - abs(dx) < hy - abs(dy):
        return (hx + RADIUS - abs(dx)) * (1 if dx >= 0 else -1), 0.0
    return 0.0, (hy + RADIUS - abs(dy)) * (1 if dy >= 0 else -1)


@njit(cache=True)
def _car_contact(old, cars, hx, hy):
    dx, dy = cars[1, 0] - cars[0, 0], cars[1, 1] - cars[0, 1]
    overlap_x, overlap_y = 2 * hx - abs(dx), 2 * hy - abs(dy)
    if overlap_x <= 0 or overlap_y <= 0:
        return False
    # Choose the last crossed separating axis (time of impact).
    entry_x = max(0.0, abs(old[1, 0] - old[0, 0]) - 2 * hx)
    entry_y = max(0.0, abs(old[1, 1] - old[0, 1]) - 2 * hy)
    tx = entry_x / (entry_x + overlap_x)
    ty = entry_y / (entry_y + overlap_y)
    if abs(tx - ty) < 1e-12:
        axis = 0 if overlap_x <= overlap_y else 1
    else:
        axis = 0 if tx > ty else 1
    normal = 1.0 if cars[1, axis] >= cars[0, axis] else -1.0
    o = overlap_x if axis == 0 else overlap_y
    closing0 = max(0.0, normal * (cars[0, axis] - old[0, axis]))
    closing1 = max(0.0, -normal * (cars[1, axis] - old[1, axis]))
    f = closing0 / (closing0 + closing1) if closing0 + closing1 > 1e-10 else 0.5
    cars[0, axis] -= normal * o * f
    cars[1, axis] += normal * o * (1 - f)
    return True


@njit(cache=True)
def _relax(disks, cars, hx, hy, iterations):
    # Quasistatic sliding is a position-constraint approximation. Repeated
    # disk-disk projections transfer a plate displacement through a pile.
    diameter = 2 * RADIUS
    for _ in range(iterations):
        largest = 0.0
        for i in range(len(disks)):
            for k in range(2):
                ox, oy = _disk_rect(disks[i, 0], disks[i, 1], cars[k, 0], cars[k, 1], hx, hy)
                disks[i, 0] += ox
                disks[i, 1] += oy
                largest = max(largest, abs(ox), abs(oy))
            for j in range(i):
                dx, dy = disks[i, 0] - disks[j, 0], disks[i, 1] - disks[j, 1]
                if abs(dx) >= diameter or abs(dy) >= diameter:
                    continue
                d2 = dx * dx + dy * dy
                if d2 >= diameter * diameter - 1e-10:
                    continue
                if d2 < 1e-12:
                    dx, dy, d2 = 1e-6, 0.0, 1e-12
                factor = (diameter / sqrt(d2) - 1.0) * 0.5
                dx, dy = dx * factor, dy * factor
                disks[j, 0] -= dx
                disks[j, 1] -= dy
                disks[i, 0] += dx
                disks[i, 1] += dy
                largest = max(largest, abs(dx), abs(dy))
        for i in range(len(disks)):
            x = _clip(disks[i, 0], RADIUS, WIDTH - RADIUS)
            y = _clip(disks[i, 1], RADIUS, HEIGHT - RADIUS)
            largest = max(largest, abs(x - disks[i, 0]), abs(y - disks[i, 1]))
            disks[i, 0], disks[i, 1] = x, y
        if largest < 0.025:
            break


@njit(cache=True)
def _unresolved(disks, robots, hx, hy):
    # A conservative final acceptance check also covers the parked car and
    # disks trapped between both vehicles. Limit numerical overlap to 1 mm.
    minimum = 2 * RADIUS - 1.0
    for i in range(len(disks)):
        x, y = disks[i, 0], disks[i, 1]
        for k in range(2):
            ox, oy = _disk_rect(x, y, robots[k, 0], robots[k, 1], hx, hy)
            if ox * ox + oy * oy > 1.0:
                return True
        for j in range(i):
            dx, dy = x - disks[j, 0], y - disks[j, 1]
            if abs(dx) < minimum and abs(dy) < minimum and dx * dx + dy * dy < minimum * minimum:
                return True
    return False


@njit(cache=True)
def _period_tick(disks, robots, velocity, command, hx, hy, amax, dt, travel, iters,
                 golden, teams):
    speed = max(hypot(command[0, 0], command[0, 1]), hypot(command[1, 0], command[1, 1]),
                hypot(velocity[0, 0], velocity[0, 1]), hypot(velocity[1, 0], velocity[1, 1]))
    count = max(1, int(ceil(dt * speed / travel)))
    h = dt / count
    mutual = False
    entered = 0
    backup = np.empty_like(disks)
    for sub in range(count):
        old = robots.copy()
        for k in range(2):
            dx = command[k, 0] - velocity[k, 0]
            dy = command[k, 1] - velocity[k, 1]
            diff = hypot(dx, dy)
            f = min(1.0, amax * h / diff) if diff > 0 else 1.0
            robots[k, 0] = _clip(old[k, 0] + h * (velocity[k, 0] + f * dx), hx, WIDTH - hx)
            robots[k, 1] = _clip(old[k, 1] + h * (velocity[k, 1] + f * dy), hy, HEIGHT - hy)
        mutual = _car_contact(old, robots, hx, hy)

        touching = False
        for i in range(len(disks)):
            for k in range(2):
                ox, oy = _disk_rect(disks[i, 0], disks[i, 1], robots[k, 0], robots[k, 1], hx, hy)
                if abs(ox) + abs(oy) > 1e-6:
                    touching = True
                    break
            if touching:
                break
        if touching:
            backup[:, :] = disks
            _relax(disks, robots, hx, hy, iters)
            # A chain wedged against a wall resists the plate. Cancel motion
            # for the blocked car if the constraints cannot be satisfied.
            blocked = False
            for k in range(2):
                if abs(old[k, 0] - robots[k, 0]) + abs(old[k, 1] - robots[k, 1]) < 1e-8:
                    continue
                for i in range(len(disks)):
                    ox, oy = _disk_rect(disks[i, 0], disks[i, 1], robots[k, 0], robots[k, 1], hx, hy)
                    if hypot(ox, oy) > 1.0:
                        robots[k, :] = old[k, :]
                        blocked = True
                        break
            if blocked:
                _car_contact(old, robots, hx, hy)
                disks[:, :] = backup
                _relax(disks, robots, hx, hy, iters)
            if _unresolved(disks, robots, hx, hy):
                robots[:, :] = old
                disks[:, :] = backup
        for k in range(2):
            velocity[k, 0] = (robots[k, 0] - old[k, 0]) / h
            velocity[k, 1] = (robots[k, 1] - old[k, 1]) / h

        if golden:
            for i in range(len(disks)):
                x, y = disks[i, 0], disks[i, 1]
                if 700 + RADIUS < y < 1300 - RADIUS:
                    if teams[i] == 1 and RADIUS < x < 400 - RADIUS:
                        entered |= 1
                    if teams[i] == 2 and 2600 + RADIUS < x < WIDTH - RADIUS:
                        entered |= 2
            if entered:
                return h * (sub + 1), entered, mutual
    return dt, 0, mutual


class Arena:
    def __init__(self, seed=0, mirror=False, config=None, *, golden=False):
        self.config = config or Config()
        self.pieces = _scatter(seed, mirror)
        self.cars = {t: Car(*STARTS[t]) for t in TEAMS}
        self.time = 0.0
        self.golden = golden
        self.limit = 60.0 if golden else 120.0
        self.golden_event = ()
        self.penalties = {t: 0 for t in TEAMS}
        self.resets = 0
        self._mutual_stall = 0.0

    @property
    def finished(self):
        return self.time >= self.limit - 1e-9 or bool(self.golden_event)

    def score(self):
        """Live red/white score, including any referee penalties entered externally."""
        totals = {t: -self.penalties[t] for t in TEAMS}
        for p in self.pieces:
            if p.grounded and in_goal(p.x, p.y, p.team):
                totals[p.team] += p.value
        return totals["red"], totals["white"]

    def step(self, red, white, dt=None):
        """Advance both velocity requests for one tick. Terminal state is frozen."""
        if self.finished:
            return
        dt = self.config.dt if dt is None else float(dt)
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        dt = min(dt, self.limit - self.time)
        cmd = np.array([red, white], dtype=float)
        if cmd.shape != (2, 2) or not np.isfinite(cmd).all():
            raise ValueError("Each team needs a finite (vx, vy) command in mm/s")
        cfg = self.config
        for k in range(2):
            speed = hypot(*cmd[k])
            if speed > cfg.max_speed:
                cmd[k] *= cfg.max_speed / speed

        cars = [self.cars[t] for t in TEAMS]
        positions = np.array([(r.x, r.y) for r in cars], dtype=float)
        velocity = np.array([(r.vx, r.vy) for r in cars], dtype=float)
        disks = np.array([(p.x, p.y) for p in self.pieces], dtype=float).reshape(-1, 2)
        flags = (np.array([0 if not p.grounded else 1 if p.team == "red" else 2
                           for p in self.pieces], dtype=np.int8) if self.golden else np.empty(0, np.int8))
        elapsed, goal, mutual = _period_tick(disks, positions, velocity, cmd,
            cfg.car_width / 2, cfg.car_height / 2, cfg.max_accel, dt,
            cfg.max_travel, cfg.solver_iterations, self.golden, flags)
        self.time = min(self.limit, self.time + elapsed)
        if self.limit - self.time < 1e-9:
            self.time = self.limit
        for p, (x, y) in zip(self.pieces, disks.tolist()):
            p.x, p.y = x, y
        for k, r in enumerate(cars):
            r.x, r.y = positions[k].tolist()
            r.vx, r.vy = velocity[k].tolist()
        if goal:
            self.golden_event = tuple(t for k, t in enumerate(TEAMS) if goal & (1 << k))
        # Approximate a referee call only when both commanded cars are stalled
        # in mutual contact. There is no recovery reset for a lone stalled car.
        stalled = (mutual and all(hypot(r.vx, r.vy) < 8 for r in cars)
                   and all(hypot(*v) > 50 for v in cmd))
        self._mutual_stall = self._mutual_stall + elapsed if stalled else 0.0
        if self._mutual_stall >= cfg.mutual_stall_seconds and not self.finished:
            self.reset_mutual_jam()

    def reset_mutual_jam(self):
        """Referee has called a mutual jam; net playing time and pieces are preserved."""
        self.cars = {t: Car(*STARTS[t]) for t in TEAMS}
        self._mutual_stall = 0.0
        self.resets += 1

    def snapshot(self):
        return {"time": self.time, "score": list(self.score()), "resets": self.resets,
                "cars": {t: asdict(r) for t, r in self.cars.items()},
                "pieces": [{**asdict(p), "value": p.value} for p in self.pieces]}


def play_match(red_factory, white_factory, *, seed=0, mirror=False, config=None,
               masses=None, max_overtimes=8, arena_factory=None):
    """Run the official sequence (masses in kg). Factory(team) returns controller(arena).

    A fresh controller is built each period. If the equal-mass rematch budget
    expires, winner is None and the official decision is still pending. The
    score tuple always refers to regulation; overtime events are separate.
    Omit masses while the vehicle is unavailable: the weight decision is then
    explicitly pending if needed.
    """
    if masses is not None and (len(masses) != 2 or
                              any(not isfinite(m) or m <= 0 or m >= 2.5 for m in masses)):
        raise ValueError("Use the two measured inspection masses in kg, each below 2.5")
    if not isinstance(max_overtimes, int) or max_overtimes < 1:
        raise ValueError("max_overtimes must be a positive computation budget")
    result = {"score": None, "winner": None, "reason": None, "periods": []}
    rng = random.Random(seed)
    for n in range(max_overtimes + 1):
        period_seed = seed if n == 0 else rng.randrange(2**63)
        arena = (arena_factory or Arena)(period_seed, mirror, config, golden=n > 0)
        red, white = red_factory("red"), white_factory("white")
        while not arena.finished:
            arena.step(red(arena), white(arena))
        score = arena.score()
        result["periods"].append({"seed": period_seed, "time": arena.time, "score": score,
                                  "golden_event": arena.golden_event, "resets": arena.resets})
        if n == 0:
            result["score"] = score
            if score[0] != score[1]:
                result.update(winner=TEAMS[int(score[1] > score[0])], reason="regulation")
                return result
        else:
            if len(arena.golden_event) == 1:
                result.update(winner=arena.golden_event[0], reason="golden_goal")
                return result
            if masses is None:
                result["reason"] = "inspection_masses_required"
                return result
            if masses[0] != masses[1]:
                result.update(winner=TEAMS[int(masses[1] < masses[0])], reason="inspection_mass")
                return result
    result["reason"] = "additional_equal_mass_overtime_required"
    return result
