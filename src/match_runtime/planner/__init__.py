"""One planner per seat and round. Units are field mm, seconds and m/s requests.

Call evaluate (full library) or special (only actions 12..15), then execute
once. The policy chooses the action. The planner owns the committed target,
approach switch, transport interlock and local collision check.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral

import numpy as np

from strategy_v2 import mini_lane as lane
from strategy_v2.mini_push import PushSkillLibraryCPU
from strategy_v2.portable.skills import (AFF_DIM, BAD_SCORE, SKILL_NAMES, WAYPOINTS,
                                         SkillLibraryCPU, _seg_blocked_cpu)


PLATE, CENTER, STATION, NATIVE = 12, 13, 14, 15
NAMES = (*SKILL_NAMES, "plate_home", "center_home", "station_640", "native")
DT = .15


def lane_candidates(cars, commands, frames, sides, fresh, golden=False):
    from .lookup import lane_candidates as query
    return query(cars, commands, frames, sides, fresh, golden)


@dataclass
class Candidates:
    mask: np.ndarray
    routes: np.ndarray
    aff: np.ndarray
    push_phase: np.ndarray
    scores: np.ndarray
    matched: int = 0
    inserted: bool = False

    @classmethod
    def empty(cls):
        return cls(np.zeros(16, bool), np.zeros((16, WAYPOINTS, 2), np.float32),
                   np.zeros((16, AFF_DIM), np.float32), np.full(16, 5, np.int32),
                   np.full(16, BAD_SCORE, np.float32))


@dataclass(frozen=True)
class Request:
    vx_m_s: float
    vy_m_s: float
    active_skill: int
    requested_skill: int
    protected: bool
    switched: bool
    pushing: bool
    reason: str


class Planner:
    """The native action is the live whole294/PPO request, never a cached velocity.

    native_push describes its executor's current push phase. loaded=False
    explicitly certifies an empty face. Unobserved cargo must use None.
    target_valid=False releases a cancelled target. Neither is inferred
    from a detector miss in the near blind region.
    """
    def __init__(self, side):
        if side not in (0, 1):
            raise ValueError("side must be 0 or 1")
        self.side = int(side)
        self.home = 510. if not side else 2490.
        self.station = 640. if not side else 2360.
        self.skills = PushSkillLibraryCPU(self.side)
        self._guard = SkillLibraryCPU(self.side)
        self._guard.best_route[7, :] = self.station, 1000.
        self._guard.best_aff[7, 0] = 1.
        self.reset()

    def reset(self):
        self.skills.reset()
        self._guard.reset()
        self.active_skill = NATIVE
        self.pushing = False
        self._pending = False
        self._now = -1.
        self._last = None
        self._lane_y = None
        self._carrying = False
        self._start = -1.
        self.batch = Candidates.empty()

    def _lane(self, skill, y, points, carrying=False):
        # mini_lane.steer uses 150 ms clock units and checks BOTH the fixed
        # and relative 328 mm envelopes. No new time stamp for a held frame.
        if self._last is None:
            return False
        age = max(0., self._now - self._last[0])
        # Quantise in seconds so np.float32(.30) still denotes two ticks.
        last = (-round(age, 6) / DT, *self._last[1:])
        cmd, _, pushing = lane.steer(self._car, self.side, y, carrying, last, 0.)
        if cmd is None:
            return False
        x, cy = self._car[:2]
        self._plans[skill] = (cmd, y, pushing)
        self.batch.routes[skill, 0] = x, y
        self.batch.routes[skill, 1:] = self.home, y
        self.batch.push_phase[skill] = 1
        self.batch.aff[skill] = (1., points, 0., 0., (abs(cy-y) + abs(x-self.home)) / 650., 0.)
        self.batch.scores[skill] = points
        self.batch.mask[skill] = True
        return True

    def _base_status(self):
        s = self.skills
        x, y = self._car[:2]
        phase = s.exec_phase
        while phase < WAYPOINTS and hypot(*(s.exec_route[phase] - self._car[:2])) < 34.:
            phase += 1
        stalled = (self._now - float(s.exec_stall[0]) > 1.35
                   and hypot(x - s.exec_stall[1], y - s.exec_stall[2]) < 35.)
        valid = (s.exec_skill == self.active_skill and phase < WAYPOINTS
                 and self._now < float(s.exec_meta[1]) and not stalled)
        return valid, valid and s.exec_pphase < 5 and phase >= s.exec_pphase

    def special(self, car_v2, opp_kin, now, *, frame=None, fresh=False, native=(0., 0.),
                native_push=False, golden=False, loaded=None, target_valid=True, approach=False):
        """Refresh only the additional actions. Native may be a pair or command dict."""
        car = np.asarray(car_v2, dtype=np.float32)
        kin = np.asarray(opp_kin, dtype=np.float32)
        if isinstance(native, dict):
            native = (native["vx_m_s"], native["vy_m_s"])
        native = tuple(map(float, native))
        now = float(now)
        if (car.shape != (7,) or kin.shape not in ((5,), (8,)) or not np.isfinite(car).all()
                or not np.isfinite(kin).all() or not isfinite(now) or now < 0 or now < self._now
                or len(native) != 2 or not all(map(isfinite, native)) or kin[4] < 0):
            raise ValueError("invalid state or reversed round clock")
        self._pending = False
        self._car, self._kin, self._now = car.copy(), kin.copy(), now
        self._native, self._native_push = native, bool(native_push)
        self._loaded = None if loaded is None else bool(loaded)
        self._plans = {}
        batch = self.batch = Candidates.empty()
        batch.mask[NATIVE] = True
        batch.aff[NATIVE, 0] = 1.
        batch.scores[NATIVE] = 0.
        batch.routes[NATIVE] = car[:2]
        old = self.active_skill
        self._alive = bool(target_valid)
        cargo = self._native_push if old == NATIVE else False
        if fresh and car[6] > .5 and car[2] >= 0:
            # kin[4] is the age of the latest fix, in seconds. A filtered
            # position estimate is not a substitute for a paired exposure.
            age = float(kin[4]) if kin[0] >= 0 else 0.
            self._last = (now - age, *map(float, car[2:6]))
        if fresh and not golden and frame is not None and car[6] > .5:
            from .lookup import _batch
            ys, matches, values = _batch(car[None], [native], [frame], [self.side], True, False,
                                          approach=approach and not native_push)
            batch.matched = int(matches[0])
            if np.isfinite(ys[0]):
                self._lane(PLATE, float(ys[0]), values[0, 0])
                self._lane(CENTER, 1000., values[0, 1])
        if kin[0] < 0 or kin[4] >= 1.5 or not _seg_blocked_cpu(
                *map(float, car[:2]), self.station, 1000., *map(float, kin[:2]), 328.):
            batch.mask[STATION] = True
            batch.routes[STATION] = self.station, 1000.
            batch.aff[STATION, 0] = 1.
            batch.aff[STATION, 4] = hypot(car[0]-self.station, car[1]-1000.) / 650.
            batch.scores[STATION] = 0.
        if old in (PLATE, CENTER):
            self._alive = (self._alive and not golden and now - self._start < lane.TIMEOUT * DT
                           and self._lane(old, self._lane_y, self._points, self._carrying))
            cargo = self._alive and self._plans[old][2]
        elif old == STATION:
            self._alive = self._alive and bool(batch.mask[STATION])
        elif old < PLATE:
            valid, cargo = self._base_status()
            self._alive = self._alive and valid
        self.pushing = bool(self._alive and cargo and self._loaded is not False)
        self._pending = True
        return batch

    def evaluate(self, car_v2, tracks, summary, opp_kin, now, golden=False, **kwargs):
        """Refresh all actions, including the strictly improving gold push supplement."""
        batch = self.special(car_v2, opp_kin, now, golden=golden, **kwargs)
        self._pending = False
        s = self.skills
        s.evaluate(self._car, tracks, summary, self._kin, now, golden)
        batch.mask[:PLATE] = s.best_aff[:, 0] > .5
        batch.aff[:PLATE] = s.best_aff
        batch.scores[:PLATE] = s.best_score
        batch.routes[:PLATE] = s.best_route
        batch.routes[:PLATE][~batch.mask[:PLATE]] = 0.
        batch.push_phase[:PLATE] = s.best_pphase
        batch.inserted = bool(s.inserted)
        self._pending = True
        return batch

    def can_switch(self, action):
        return (isinstance(action, Integral) and 0 <= action <= NATIVE
                and bool(self.batch.mask[action]) and (action == self.active_skill or not self.pushing))

    def execute(self, action_id):
        """Apply a chosen action immediately unless a valid push is in progress."""
        if not self._pending:
            raise RuntimeError("evaluate or special required once per command")
        if not isinstance(action_id, Integral) or not 0 <= action_id <= NATIVE:
            raise ValueError("invalid action")
        self._pending = False
        incoming = int(action_id)
        old = self.active_skill
        protected = self.pushing and incoming != old
        if protected:
            action, reason = old, "protected"
        elif self.batch.mask[incoming]:
            action, reason = incoming, "selected"
        elif self._alive and old != NATIVE:
            action, reason = old, "continue"
        else:
            action, reason = NATIVE, "unavailable"
        commit = action != old or not self._alive
        if action < PLATE:
            cmd = self.skills.execute(self._car, self._kin, self._now, action, commit)
            cargo = self.skills.exec_meta[5] > .5
        elif action in (PLATE, CENTER):
            cmd, self._lane_y, self._carrying = self._plans[action]
            if commit:
                self._start = self._now
                self._points = float(self.batch.scores[action])
            cargo = self._carrying
        elif action == STATION:
            # Use the original locked-heading controller and its 328 mm veto.
            cmd = self._guard.execute(self._car, self._kin, self._now, 7, True)
            cargo = False
        else:
            cmd, cargo = self._native, self._native_push
        self.active_skill = action
        self.pushing = bool(cargo and self._loaded is not False)
        return Request(float(cmd[0]), float(cmd[1]), action, incoming, protected,
                       action != old, self.pushing, reason)
