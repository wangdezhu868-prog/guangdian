"""Opt-in CPU experiment for anchor-dependent interception races.

Keep the archived portable evaluator and the GPU reference byte-for-byte intact.
"""
from math import hypot

from strategy_v2.portable.skills import SKILL_ID, SkillLibraryCPU


INTERCEPT = SKILL_ID["tempo_intercept"]
SPOIL = SKILL_ID["gold_spoil"]


def _retry_order(tracks, kin, golden):
    """Find lanes where a later anchor could have a less restrictive race.

    This is a conservative prefilter. The real evaluator still applies the
    visibility, value, occupancy, time and arrival tests to every proposal.
    """
    if kin[0] < 0. or float(kin[4]) >= 1.8:
        return (), ()
    ox, oy = map(float, kin[:2])
    distances = {}
    nearest = {}
    retry = set()
    for i, row in enumerate(tracks):
        if row[4] < 0 or row[5] < .14:
            continue
        x, y = map(float, row[:2])
        distance = hypot(x - ox, y - oy)
        distances[i] = distance
        # Exactly the lane keys used by portable.skills. Each skill tries
        # both signs. For fixed lane and sign the rear scan is anchor-free.
        lanes = [(INTERCEPT, min(2760., max(240., round(x / 70.) * 70.)))]
        if golden:
            lanes.append((SPOIL, min(2750., max(250., x))))
        for key in lanes:
            if distance > nearest.get(key, distance):
                retry.add(key[0])
            else:
                nearest[key] = distance
    if not retry:
        return (), ()
    order = list(range(len(tracks)))
    for slot, source in zip(distances, sorted(distances, key=distances.get, reverse=True)):
        order[slot] = source
    return sorted(retry), order


class AnchorSkillLibraryCPU(SkillLibraryCPU):
    """Use only when explicitly selected by an offline experiment."""

    def __init__(self, team):
        super().__init__(team)
        self._retry = SkillLibraryCPU(team)

    def evaluate(self, car_v2, tracks, summary, opp_kin, now, golden=False):
        result = super().evaluate(car_v2, tracks, summary, opp_kin, now, golden)
        skills, order = _retry_order(tracks, opp_kin, golden)
        if not skills:
            return result
        # Within a repeated strip, a farther eligible anchor maximizes
        # t_opp_arr. If it fails the race then all nearer ones fail too.
        # A single stable descending pass therefore recovers the existence
        # test without changing the recorded belief or the archived code.
        other = self._retry
        other.evaluate(car_v2, tracks[order], summary, opp_kin, now, golden)
        for skill in skills:
            if (other.best_aff[skill, 0] > .5
                    and other.best_score[skill] > self.best_score[skill]):
                self.best_score[skill] = other.best_score[skill]
                self.best_route[skill] = other.best_route[skill]
                self.best_aff[skill] = other.best_aff[skill]
                self.best_pphase[skill] = other.best_pphase[skill]
        return result
