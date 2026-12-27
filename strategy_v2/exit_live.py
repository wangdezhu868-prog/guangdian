"""Portable counterpart of exit_control._observe and _raid, with no GPU imports."""
from dataclasses import dataclass
import math

import numpy as np

from strategy_v2.exit_gates import STEPS, trigger, validate
from strategy_v2.portable.skills import SKILL_ID, WAYPOINTS
from strategy_v2.portable_runtime import PhaseLivePolicy


CLEAR = SKILL_ID["exile_clear"]
RECON = SKILL_ID["active_recon_raid"]


@dataclass
class _GuardHistory:
    entry_score: float
    entry_x: float
    entry_y: float
    in_home: bool = False
    in_away: bool = False
    home_visits: int = 0
    away_visits: int = 0
    home_dwell: float = 0.
    away_dwell: float = 0.
    last_return: float = -120.
    return_runs: int = 0

    def observe(self, side, car, summary, post, kin, now, hold_since):
        """Update once per 150 ms control tick, starting one tick after locking."""
        ox = kin[0] if side == 0 else 3000. - kin[0]
        dy = abs(kin[1] - 1000.)
        vx = kin[2] if side == 0 else -kin[2]
        fresh = kin[4] < np.float32(.45) and kin[0] > 0.
        near_home = fresh and ox < 870. and dy < 680.
        near_away = fresh and ox > 2130. and dy < 680.
        if fresh:
            if ox > 1150.:
                self.in_home = False
            if ox < 1850.:
                self.in_away = False
            if near_home and not self.in_home:
                self.in_home = True
                self.home_visits += 1
            if near_away and not self.in_away:
                self.in_away = True
                self.away_visits += 1
                self.last_return = now
                if vx > 100.:
                    self.return_runs += 1
        self.home_dwell = np.float32(.98142469 * self.home_dwell + .01857531 * float(near_home))
        self.away_dwell = np.float32(.98142469 * self.away_dwell + .01857531 * float(near_away))
        shift = math.hypot(car[0] - self.entry_x, car[1] - self.entry_y)
        # Preserve the feature order and float32 thresholds used in GPU fitting.
        features = np.array([
            (120. - np.float32(now)) / 30., self.entry_score / 20., summary[0] / 20.,
            max(0., summary[1] - .55 * summary[9]) / 20., summary[9] / 12.,
            (np.float32(now) - np.float32(hold_since)) / 100., near_home, near_away,
            ox / 3000., dy / 1000., vx / 650., math.hypot(vx, kin[3]) / 650.,
            min(self.home_visits, 8) / 8., min(self.away_visits, 8) / 8.,
            self.home_dwell, self.away_dwell, post[1], post[4], kin[7],
            min(self.return_runs, 8) / 8., min(1., shift / 300.),
            min(1., (np.float32(now) - np.float32(self.last_return)) / 30.),
        ], dtype=np.float32)
        return features, bool(fresh and now - hold_since >= 1.5)


def _raid(skills, car, kin, now, release):
    """Override only the selected option and its route. Keep V2 motion and avoidance."""
    if release:
        skills.exec_skill = -1
        skills.exec_phase = WAYPOINTS
        skills.exec_meta.fill(0.)
    busy = skills.exec_phase < WAYPOINTS and now < float(skills.exec_meta[1])
    if skills.exec_skill == CLEAR and busy:
        return CLEAR, False
    if skills.best_aff[CLEAR, 0] > .5 and skills.best_aff[CLEAR, 1] > 0.:
        return CLEAR, True
    if skills.exec_skill == RECON and busy:
        return RECON, False

    mx, my = car[:2]
    red = skills.side == 0
    depth = mx if red else 3000. - mx
    away_x = 2800. if red else 200.
    flank = 540. if my < 1000. else 1460.
    if depth <= 2300. and kin[4] < 1.5 and abs(kin[1] - 1000.) > 100.:
        flank = 1460. if kin[1] < 1000. else 540.
    if depth > 2300. and abs(my - flank) < 120.:
        away_x = 2340. if red else 660.
        flank = 2000. - flank
    entry = mx if depth > 700. else (700. if red else 2300.)
    if depth > 2300. and abs(flank - my) > 550.:
        entry = away_x
    route = skills.best_route[RECON]
    route[0] = entry, my
    route[1] = entry, flank
    route[2:] = away_x, flank
    skills.best_aff[RECON, 0] = 1.
    skills.best_aff[RECON, 4] = .55 + (abs(mx - away_x) + abs(my - flank)) / 650.
    skills.best_pphase[RECON] = 5
    return RECON, True


class DynamicLivePolicy(PhaseLivePolicy):
    """Guard at 4 estimated points after 20 s, optionally leave once in regulation.

    Supply the complete model JSON dictionary for learned gates. The default
    'static' keeps the original guard. Call reset(golden=True) for a new gold round.
    """

    def __init__(self, team: str, *, gate: str = "static", weights: dict | None = None,
                 regular_model="models/psro_br_2.onnx", golden_model="models/ppo_generalist.onnx"):
        validate(gate, weights)
        self.gate = gate
        self.weights = weights
        super().__init__(team, regular_model=regular_model, golden_model=golden_model,
                         bank_threshold=4, bank_after_s=20.)
        if gate != "static":
            self.regular.action_filter = self._filter_action

    def reset(self, *, golden: bool = False):
        super().reset(golden=golden)
        self.bank_threshold = 4
        self.raid_since = None
        self._history = None
        self._last_window = None

    def _filter_action(self, car, summary, post, kin, now, chosen, do_switch):
        if self.hold_since is None:
            return chosen, do_switch
        if self.raid_since is not None:
            return _raid(self.regular.skills, car, kin, now, release=False)
        if self._history is None:
            self._history = _GuardHistory(summary[0], car[0], car[1])
        features, allowed = self._history.observe(
            self.regular.side, car, summary, post, kin, now, self.hold_since)
        # Use match time, never a packet count. Skip missed windows and check
        # the first packet in [scheduled time, scheduled time + 150 ms) only.
        step = math.floor(now / .15 + 1.e-9)
        if step in STEPS and step != self._last_window:
            self._last_window = step
            if allowed:
                features[0] = (120. - np.float32(step * .15)) / 30.
                if trigger(self.gate, features, self.weights):
                    self.raid_since = now
                    self.bank_threshold = None  # lift the parent's clamp until reset
                    return _raid(self.regular.skills, car, kin, now, release=True)
        return chosen, do_switch

    def command(self, observation: dict, **kwargs):
        result = super().command(observation, **kwargs)
        if self.raid_since is not None and result["action"] != "stop":
            result["raid_since_s"] = self.raid_since
        return result
