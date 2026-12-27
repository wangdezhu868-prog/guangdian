"""Local observations and a single irreversible transition from guarding to a clear.

The 4-point / 20s waiting condition is inherited from ClosingSkills. The expert
uses only local tracking, V2's recon option 8 and the existing strip clear 3.
"""
import warp as wp


TIMES = (90., 99., 105., 108., 110.4, 112.5)
STEPS = tuple(round(t / .15) for t in TIMES)
FEATURES = (
    "seconds_left", "entry_score", "home_estimate", "visible_enemy", "phantom",
    "held_duration", "rival_home", "rival_away", "rival_x", "rival_flank",
    "rival_forward", "rival_speed", "home_visits", "away_visits",
    "home_dwell", "away_dwell", "raid_posterior", "guard_posterior", "switch_alert",
    "return_runs", "own_shift", "last_return_age",
)


@wp.kernel(enable_backward=False)
def _observe(cars: wp.array3d(dtype=float), kin: wp.array3d(dtype=float),
             sums: wp.array3d(dtype=float), post: wp.array3d(dtype=float),
             holding: wp.array3d(dtype=float), active: wp.array(dtype=int),
             now: float, memory: wp.array2d(dtype=float), x: wp.array2d(dtype=float),
             allowed: wp.array(dtype=int)):
    w = wp.tid()
    s = w % 2
    allowed[w] = 0
    if active[w] == 0 or holding[w, s, 0] != 1.0:
        return
    depth = wp.where(s == 0, cars[w, s, 0], 3000.0 - cars[w, s, 0])
    if memory[w, 0] < 0.5:
        memory[w, 0] = 1.0
        memory[w, 1] = sums[w, s, 0]
        memory[w, 2] = depth
        memory[w, 3] = cars[w, s, 1]
        memory[w, 10] = -120.0
    ox = wp.where(s == 0, kin[w, s, 0], 3000.0 - kin[w, s, 0])
    dy = wp.abs(kin[w, s, 1] - 1000.0)
    vx = wp.where(s == 0, kin[w, s, 2], -kin[w, s, 2])
    speed = wp.length(wp.vec2(vx, kin[w, s, 3]))
    fresh = kin[w, s, 4] < 0.45 and kin[w, s, 0] > 0.0
    near_home = fresh and ox < 870.0 and dy < 680.0
    near_away = fresh and ox > 2130.0 and dy < 680.0
    # Count a new visit only after crossing the outer reset boundary.
    if fresh:
        if ox > 1150.0:
            memory[w, 4] = 0.0
        if ox < 1850.0:
            memory[w, 5] = 0.0
        if near_home and memory[w, 4] == 0.0:
            memory[w, 4] = 1.0
            memory[w, 6] += 1.0
        if near_away and memory[w, 5] == 0.0:
            memory[w, 5] = 1.0
            memory[w, 7] += 1.0
            memory[w, 10] = now
            if vx > 100.0:
                memory[w, 11] += 1.0
    # 8-second exponential dwell filters, distinct from trip counts.
    memory[w, 8] = 0.98142469 * memory[w, 8] + 0.01857531 * float(near_home)
    memory[w, 9] = 0.98142469 * memory[w, 9] + 0.01857531 * float(near_away)
    shift = wp.length(wp.vec2(depth - memory[w, 2], cars[w, s, 1] - memory[w, 3]))
    x[w, 0] = (120.0 - now) / 30.0
    x[w, 1] = memory[w, 1] / 20.0
    x[w, 2] = sums[w, s, 0] / 20.0
    x[w, 3] = wp.max(0.0, sums[w, s, 1] - 0.55 * sums[w, s, 9]) / 20.0
    x[w, 4] = sums[w, s, 9] / 12.0
    x[w, 5] = (now - holding[w, s, 1]) / 100.0
    x[w, 6] = float(near_home)
    x[w, 7] = float(near_away)
    x[w, 8] = ox / 3000.0
    x[w, 9] = dy / 1000.0
    x[w, 10] = vx / 650.0
    x[w, 11] = speed / 650.0
    x[w, 12] = wp.min(memory[w, 6], 8.0) / 8.0
    x[w, 13] = wp.min(memory[w, 7], 8.0) / 8.0
    x[w, 14] = memory[w, 8]
    x[w, 15] = memory[w, 9]
    x[w, 16] = post[w, s, 1]
    x[w, 17] = post[w, s, 4]
    x[w, 18] = kin[w, s, 7]
    x[w, 19] = wp.min(8.0, memory[w, 11]) / 8.0
    x[w, 20] = wp.min(1.0, shift / 300.0)
    x[w, 21] = wp.min(1.0, (now - memory[w, 10]) / 30.0)
    allowed[w] = int(fresh and now - holding[w, s, 1] >= 1.5)


@wp.kernel(enable_backward=False)
def _raid(cars: wp.array3d(dtype=float), kin: wp.array3d(dtype=float),
          now: float, release: int, allowed: wp.array(dtype=int), holding: wp.array3d(dtype=float),
          flags: wp.array2d(dtype=int), skill: wp.array2d(dtype=int), phase: wp.array2d(dtype=int),
          meta: wp.array3d(dtype=float), aff: wp.array4d(dtype=float), route: wp.array4d(dtype=float),
          push_start: wp.array3d(dtype=int), chosen: wp.array2d(dtype=int), switch: wp.array2d(dtype=int)):
    w = wp.tid()
    s = w % 2
    mx = cars[w, s, 0]
    my = cars[w, s, 1]
    depth = wp.where(s == 0, mx, 3000.0 - mx)
    if release != 0 and allowed[w] != 0:
        flags[w, 0] = 1
        holding[w, s, 0] = 4.0
        # Cancel any stale command or stall timeout accumulated while waiting.
        skill[w, s] = -1
        phase[w, s] = 6
        for j in range(6):
            meta[w, s, j] = 0.0
    if flags[w, 0] == 0:
        return
    if depth > 2350.0 and wp.abs(my - 1000.0) < 720.0:
        flags[w, 1] = 1
    clear = aff[w, s, 3, 0] > 0.5 and aff[w, s, 3, 1] > 0.0
    cur = skill[w, s]
    busy = phase[w, s] < 6 and now < meta[w, s, 1]
    if cur == 3 and busy:
        chosen[w, s] = 3
        switch[w, s] = 0
        return
    if clear:
        chosen[w, s] = 3
        switch[w, s] = 1
        flags[w, 2] = 1
        return
    # Approach the far goal via a flank, never drive straight through the goal.
    # Use the same two flank centers as V2 option 8, with an own-goal exit leg.
    chosen[w, s] = 8
    switch[w, s] = 0
    if cur == 8 and busy:
        return
    away_x = wp.where(s == 0, 2800.0, 200.0)
    flank = wp.where(my < 1000.0, 540.0, 1460.0)
    if kin[w, s, 4] < 1.5 and wp.abs(kin[w, s, 1] - 1000.0) > 100.0:
        flank = wp.where(kin[w, s, 1] < 1000.0, 1460.0, 540.0)
    if depth > 2300.0:
        flank = wp.where(my < 1000.0, 540.0, 1460.0)
    if depth > 2300.0 and wp.abs(my - flank) < 120.0:
        # Scan across the mouth from outside the scoring area.
        away_x = wp.where(s == 0, 2340.0, 660.0)
        flank = 2000.0 - flank
    entry = wp.where(s == 0, 700.0, 2300.0)
    if depth > 700.0:
        entry = mx
    if depth > 2300.0 and wp.abs(flank - my) > 550.0:
        entry = away_x
    for j in range(6):
        route[w, s, 8, 2*j] = wp.where(j < 2, entry, away_x)
        route[w, s, 8, 2*j+1] = wp.where(j == 0, my, flank)
    aff[w, s, 8, 0] = 1.0
    aff[w, s, 8, 4] = 0.55 + (wp.abs(mx - away_x) + wp.abs(my - flank)) / 650.0
    push_start[w, s, 8] = 5
    switch[w, s] = 1
