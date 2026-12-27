"""CUDA bridge from live intentions to V2 committed six-waypoint options.

The caller clamps intent 1 to zero *after* V2 execution. Only the candidate
side (alternating red/white) is changed. Reuses V2 flank geometry, occupancy
test, option 3 clears and the time-normalized strip objective from skills.py.
"""
import warp as wp

from strategy_v2.skills import _seg_blocked_car


@wp.kernel(enable_backward=False)
def _steer(cars: wp.array3d(dtype=float), kin: wp.array3d(dtype=float), now: float,
           intent: wp.array(dtype=int), prev_intent: wp.array(dtype=int),
           skill: wp.array2d(dtype=int), phase: wp.array2d(dtype=int),
           meta: wp.array3d(dtype=float), stall: wp.array3d(dtype=float),
           aff: wp.array4d(dtype=float), route: wp.array4d(dtype=float),
           push_start: wp.array3d(dtype=int), chosen: wp.array2d(dtype=int),
           switch: wp.array2d(dtype=int)):
    w = wp.tid()
    s = w % 2
    mode = intent[w]
    old = prev_intent[w]
    if mode == 0 and old <= 0:
        return
    me = wp.vec2(cars[w, s, 0], cars[w, s, 1])
    cur = skill[w, s]
    stuck = (now - stall[w, s, 0] > 1.35 and
             wp.length(me - wp.vec2(stall[w, s, 1], stall[w, s, 2])) < 35.0)
    busy = cur >= 0 and phase[w, s] < 6 and now < meta[w, s, 1] and not stuck
    if mode == 5 and busy and cur <= 2 and meta[w, s, 5] > 0.5:
        # A pushing face can occlude the very strip that it carries.
        chosen[w, s] = cur
        switch[w, s] = 0
        return
    delivery = int(-1)
    if mode == 5:
        quality = float(0.0)
        for j in range(3):
            eta = aff[w, s, j, 4]
            if aff[w, s, j, 0] > 0.5 and aff[w, s, j, 1] > 0.0 and eta > 0.0 and eta <= 120.0 - now:
                merit = aff[w, s, j, 1] / (0.60 + 0.42 * eta)
                if merit > quality:
                    delivery = j
                    quality = merit
    if (mode == 0 or mode == 1 or (mode == 5 and delivery < 0)) and old != mode:
        # Free the previous synthetic option before returning control to BR2.
        skill[w, s] = -1
        phase[w, s] = 6
        for k in range(6):
            meta[w, s, k] = 0.0
        stall[w, s, 0] = now
        stall[w, s, 1] = me[0]
        stall[w, s, 2] = me[1]
    if mode == 0 or (mode == 5 and delivery < 0):
        return
    if mode == 1:
        # No synthetic commits while parked. Caller suppresses midfield fallback.
        chosen[w, s] = -1
        switch[w, s] = 0
        return
    if mode == 5:
        chosen[w, s] = delivery
        switch[w, s] = int(not busy or cur != delivery or old != mode)
        return
    if mode == 4:
        if busy and cur == 3 and old == mode:
            chosen[w, s] = 3
            switch[w, s] = 0
            return
        if aff[w, s, 3, 0] > 0.5 and aff[w, s, 3, 1] > 0.0:
            chosen[w, s] = 3
            switch[w, s] = 1
            return
    option = wp.where(mode == 2, 7, 8)
    chosen[w, s] = option
    switch[w, s] = 0
    if busy and cur == option and old == mode:
        return
    seen = kin[w, s, 0] >= 0.0 and kin[w, s, 4] < 1.5
    rival = wp.where(seen, wp.vec2(kin[w, s, 0], kin[w, s, 1]), wp.vec2(-1000.0, -1000.0))
    depth = wp.where(s == 0, me[0], 3000.0 - me[0])
    home_x = wp.where(mode == 2, 365.0, 840.0)
    x = wp.where(s == 0, home_x, 3000.0 - home_x)
    target = wp.vec2(x, 1000.0)
    flank = wp.where(me[1] < 1000.0, 540.0, 1460.0)
    if seen and wp.abs(rival[1] - 1000.0) > 100.0:
        flank = wp.where(rival[1] < 1000.0, 1460.0, 540.0)
    # Try both right-angle approaches, then each flank. At the far goal,
    # sweep the viewing corridor from outside the scoring rectangle.
    r0 = me
    r1 = me
    end = me
    for attempt in range(4):
        lane = wp.where(attempt % 2 == 0, flank, 2000.0 - flank)
        a = wp.vec2(me[0], lane)
        b = wp.vec2(x, lane)
        goal = target
        if mode == 4:
            entry = me[0]
            if depth < 700.0 and attempt < 2:
                entry = wp.where(s == 0, 700.0, 2300.0)
            if depth > 2300.0 and wp.abs(me[1] - 1000.0) > 340.0:
                entry = wp.where(s == 0, 2340.0, 660.0)
                if attempt % 2 == 0:
                    lane = wp.where(me[1] < 1000.0, 1460.0, 540.0)
                else:
                    lane = wp.where(me[1] < 1000.0, 540.0, 1460.0)
            a = wp.vec2(entry, me[1])
            b = wp.vec2(entry, lane)
            goal = wp.vec2(wp.where(s == 0, 2800.0, 200.0), lane)
        elif attempt < 2:
            a = wp.where(attempt == 0, wp.vec2(me[0], 1000.0), wp.vec2(x, me[1]))
            b = a
        if (not _seg_blocked_car(me, a, rival, 328.0)
                and not _seg_blocked_car(a, b, rival, 328.0)
                and not _seg_blocked_car(b, goal, rival, 328.0)):
            r0 = a
            r1 = b
            end = goal
            break
    for j in range(6):
        pt = wp.where(j == 0, r0, wp.where(j == 1, r1, end))
        route[w, s, option, 2*j] = pt[0]
        route[w, s, option, 2*j+1] = pt[1]
        aff[w, s, option, j] = 0.0
    aff[w, s, option, 0] = 1.0
    aff[w, s, option, 4] = 0.55 + (wp.length(me-r0) + wp.length(r0-r1) + wp.length(r1-end)) / 650.0
    push_start[w, s, option] = 5
    switch[w, s] = 1
