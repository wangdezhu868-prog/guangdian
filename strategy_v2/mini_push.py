"""Opt-in CPU gold route experiment. No device I/O, no change to the default policy."""
import numpy as np

from strategy_v2.mini_push_candidates import blocked_push
from strategy_v2.portable.skills import SKILL_ID, SkillLibraryCPU


BLITZ = SKILL_ID["gold_blitz"]
MARGIN = np.float32(1.e-4)


def improves(candidate, baseline):
    # Both operands and the addition in mini_plan_kernel.merge are float32.
    return bool(np.float32(candidate) > np.float32(baseline) + MARGIN)


class PushSkillLibraryCPU(SkillLibraryCPU):
    """Mode 2 of mini_plan_warp, with stock waypoint execution and avoidance."""

    def reset(self):
        super().reset()
        self.inserted = False

    def __init__(self, team):
        super().__init__(team)
        self.inserted = False

    def evaluate(self, car_v2, tracks, summary, opp_kin, now, golden=False):
        super().evaluate(car_v2, tracks, summary, opp_kin, now, golden)
        self.inserted = False
        if golden:
            proposal = blocked_push(self.side, car_v2, tracks, summary, opp_kin, now)
            if proposal is not None and improves(proposal[0], self.best_score[BLITZ]):
                score, route, features = proposal
                self.best_score[BLITZ] = score
                self.best_route[BLITZ] = route
                self.best_aff[BLITZ] = features
                self.best_pphase[BLITZ] = 3
                self.inserted = True
        return self.best_score, self.best_aff
