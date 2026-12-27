"""NumPy mirror of feint_motion._steer. Clamp intent 1 after execution."""
import math

import numpy as np

from strategy_v2.flow_motion_cpu import steer as flow_steer
from strategy_v2.portable.skills import _seg_blocked_cpu


def _flank_path(me, rival, side, mode, sign):
    d = (2200., 1400., 2800., 530.)[mode - 6]
    x = d if side == 0 else 3000. - d
    goal = x, 1000. + sign * (370. if mode == 9 else 460.)

    def blocked(a, b):
        return _seg_blocked_cpu(*a, *b, *rival, 328.)

    if blocked(goal, goal):
        goal = x, 1000. + sign * 810.
    if not blocked(me, goal):
        return goal, goal, goal
    pts = [(rival[0] + dx, rival[1] + dy) for dy in (-376., 376.) for dx in (-376., 376.)]
    pts = [(x, y) for x, y in pts if 150. <= x <= 2850. and 150. <= y <= 1850.]
    best = math.inf
    proposal = me, me, me
    for a in pts:
        if blocked(me, a):
            continue
        for b in pts:
            if blocked(a, b) or blocked(b, goal):
                continue
            dist = math.dist(me, a) + math.dist(a, b) + math.dist(b, goal)
            if dist < best:
                best = dist
                proposal = a, b, goal
    return proposal


def steer(skills, car, kin, now, intent, prev_intent, flank, chosen, do_switch):
    """Return (skill, switch) before SkillLibraryCPU.execute; flank is a world y sign."""
    if intent < 0:
        return chosen, do_switch
    if intent < 6:
        return flow_steer(skills, car, kin, now, intent, prev_intent, chosen, do_switch)
    me = float(car[0]), float(car[1])
    sign = -1. if flank < 0 else 1.
    if intent == 8:
        t = np.float32(now)
        stall = skills.exec_stall
        stuck = (t - stall[0] > np.float32(1.35) and
                 math.dist(me, stall[1:3]) < 35.)
        if (skills.exec_skill == 3 and prev_intent == intent and skills.exec_phase < 6 and
                t < skills.exec_meta[1] and not stuck):
            return 3, False
        depth = me[0] if skills.side == 0 else 3000. - me[0]
        if depth >= 1800. and sign * (me[1] - 1000.) > 100.:
            if skills.best_aff[3, 0] > .5 and skills.best_aff[3, 1] > 0.:
                return 3, True
    seen = kin[0] >= 0. and kin[4] < 1.5
    rival = (float(kin[0]), float(kin[1])) if seen else (-1000., -1000.)
    a, b, goal = _flank_path(me, rival, skills.side, intent, sign)
    option = 7 if intent == 9 else 8
    skills.best_route[option, :2] = a, b
    skills.best_route[option, 2:] = goal
    eta = .55 + (math.dist(me, a) + math.dist(a, b) + math.dist(b, goal)) / 650.
    skills.best_aff[option] = 1., 0., 0., 0., eta, 0.
    skills.best_pphase[option] = 5
    return option, True
