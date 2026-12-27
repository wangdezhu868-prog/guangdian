"""Portable mirror of flow_motion._steer for NumPy/ONNX controllers.

Call after evaluation and before SkillLibraryCPU.execute. The caller must
zero the final command for intent 1, including during the first parked tick.
"""
import math

import numpy as np

from strategy_v2.portable.skills import _seg_blocked_cpu


def steer(skills, car, kin, now, intent, prev_intent, chosen, do_switch):
    """Translate one intention to a V2 proposal, retaining ongoing push routes."""
    if intent == 0 and prev_intent <= 0:
        return chosen, do_switch
    mx, my = float(car[0]), float(car[1])
    cur = skills.exec_skill
    meta, stall = skills.exec_meta, skills.exec_stall
    t = np.float32(now)
    stuck = (t - stall[0] > np.float32(1.35) and
             math.hypot(mx - float(stall[1]), my - float(stall[2])) < 35.)
    busy = cur >= 0 and skills.exec_phase < 6 and t < meta[1] and not stuck
    if intent == 5 and busy and cur <= 2 and meta[5] > .5:
        return cur, False
    aff = skills.best_aff
    delivery = -1
    if intent == 5:
        quality = 0.
        for j in range(3):
            eta = aff[j, 4]
            if aff[j, 0] > .5 and aff[j, 1] > 0. and 0. < eta <= np.float32(120.) - t:
                merit = aff[j, 1] / (np.float32(.60) + np.float32(.42)*eta)
                if merit > quality:
                    delivery, quality = j, merit
    delegate = intent == 0 or (intent == 5 and delivery < 0)
    if (delegate or intent == 1) and prev_intent != intent:
        skills.exec_skill = -1
        skills.exec_phase = 6
        meta.fill(0.)
        stall[:] = t, mx, my
    if delegate:
        return chosen, do_switch
    if intent == 1:
        return -1, False
    if intent == 5:
        return delivery, bool(not busy or cur != delivery or prev_intent != intent)
    if intent == 4:
        if busy and cur == 3 and prev_intent == intent:
            return 3, False
        if aff[3, 0] > .5 and aff[3, 1] > 0.:
            return 3, True

    option = 7 if intent == 2 else 8
    if busy and cur == option and prev_intent == intent:
        return option, False
    seen = kin[0] >= 0. and kin[4] < 1.5
    rival = (float(kin[0]), float(kin[1])) if seen else (-1000., -1000.)
    red = skills.side == 0
    depth = mx if red else 3000. - mx
    home_x = 365. if intent == 2 else 840.
    x = home_x if red else 3000. - home_x
    target = x, 1000.
    flank = 540. if my < 1000. else 1460.
    if seen and abs(rival[1] - 1000.) > 100.:
        flank = 1460. if rival[1] < 1000. else 540.
    me = mx, my
    r0 = r1 = end = me
    for attempt in range(4):
        lane = flank if attempt % 2 == 0 else 2000. - flank
        a, b, goal = (mx, lane), (x, lane), target
        if intent == 4:
            entry = mx
            if depth < 700. and attempt < 2:
                entry = 700. if red else 2300.
            if depth > 2300. and abs(my - 1000.) > 340.:
                entry = 2340. if red else 660.
                if attempt % 2 == 0:
                    lane = 1460. if my < 1000. else 540.
                else:
                    lane = 540. if my < 1000. else 1460.
            a, b = (entry, my), (entry, lane)
            goal = (2800. if red else 200.), lane
        elif attempt < 2:
            a = b = (mx, 1000.) if attempt == 0 else (x, my)
        if not any(_seg_blocked_cpu(*start, *stop, *rival, 328.)
                   for start, stop in ((me, a), (a, b), (b, goal))):
            r0, r1, end = a, b, goal
            break
    skills.best_route[option, :2] = r0, r1
    skills.best_route[option, 2:] = end
    eta = .55 + (math.dist(me, r0) + math.dist(r0, r1) + math.dist(r1, end)) / 650.
    aff[option] = 1., 0., 0., 0., eta, 0.
    skills.best_pphase[option] = 5
    return option, True
