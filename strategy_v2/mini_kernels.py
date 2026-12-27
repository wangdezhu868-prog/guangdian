"""Derived from device_arena and arena_v2 via mini_geometry.generated()."""
import warp as wp
from win_lab.device_arena import DT, _car_mm, _new_frame, _scoring

@wp.func
def _fov(eye: wp.vec2, point: wp.vec2):
    d = point - eye
    ax = wp.abs(d[0])
    ay = wp.abs(d[1])
    forward = wp.max(ax, ay) - 147.0
    transverse = wp.min(ax, ay)
    return (forward > 0.0 and transverse <= forward*0.90040404 and
            forward*forward + transverse*transverse <= 1350.0*1350.0)


@wp.func
def _blocked(eye: wp.vec2, point: wp.vec2, enemy: wp.vec2):
    near = float(0.0)
    far = float(1.0)
    for dim in range(2):
        origin = eye[dim] - enemy[dim]
        delta = point[dim] - eye[dim]
        if wp.abs(delta) < 1.e-7:
            if wp.abs(origin) > 147.0:
                return False
        else:
            t1 = (-147.0-origin)/delta
            t2 = (147.0-origin)/delta
            near = wp.max(near, wp.min(t1,t2))
            far = wp.min(far, wp.max(t1,t2))
            if near > far:
                return False
    return near < 1.0 and far > 0.0


@wp.kernel(enable_backward=False)
def _navigation_v2(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    seeds: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    lidar_opponent: wp.array2d(dtype=int),
    shared_localization: int,
    dr_params: wp.array2d(dtype=float),
    cars_v2: wp.array3d(dtype=float),
    legacy_cars: wp.array3d(dtype=float),
    camera_ticks: wp.array2d(dtype=int),
):
    w, side = wp.tid()
    if active[w] == 0:
        return
    t = ticks[w]
    nscale = dr_params[w, 5]
    own = _car_mm(q, w, side)
    other = _car_mm(q, w, 1 - side)

    # Update legacy 5 Hz camera-rate navigation buffer identically to DeviceArena.
    if _new_frame(t):
        rng_leg = wp.rand_init(seeds[w], t * 128 + side * 64 + 32)
        for j in range(2):
            legacy_cars[w, side, j] = wp.clamp(
                own[j] + 12.0 * nscale * wp.randn(rng_leg),
                147.0,
                2853.0 - float(j) * 1000.0,
            )
            legacy_cars[w, side, j + 2] = -1.0
            if _fov(own, other):
                legacy_cars[w, side, j + 2] = wp.clamp(
                    other[j] + 12.0 * nscale * wp.randn(rng_leg),
                    147.0,
                    2853.0 - float(j) * 1000.0,
                )

    if lidar_opponent[w, side] == 0:
        # Both competitors receive exactly the same camera-rate positions.
        # Estimate velocity only from consecutive visible noisy observations.
        if not _new_frame(t):
            return
        prev_tick = camera_ticks[w, side]
        visible = legacy_cars[w, side, 2] >= 0.0
        for j in range(2):
            pos = legacy_cars[w, side, j + 2]
            speed = float(0.0)
            if visible and prev_tick >= 0 and t > prev_tick:
                dt = float(t - prev_tick) * DT
                diff = (pos - cars_v2[w, side, j + 2]) / dt
                speed = wp.clamp(0.55 * diff + 0.45 * cars_v2[w, side, j + 4], -900.0, 900.0)
            cars_v2[w, side, j] = legacy_cars[w, side, j]
            cars_v2[w, side, j + 2] = pos
            cars_v2[w, side, j + 4] = speed
        cars_v2[w, side, 6] = float(visible)
        camera_ticks[w, side] = wp.where(visible, t, -1)
        return

    # Simulated LiDAR tracker provides noisy poses and velocity at control rate.
    rng = wp.rand_init(seeds[w], t * 192 + side * 96 + 7)
    own_x = wp.clamp(own[0] + 10.0 * nscale * wp.randn(rng), 147.0, 2853.0)
    own_y = wp.clamp(own[1] + 10.0 * nscale * wp.randn(rng), 147.0, 1853.0)
    cars_v2[w, side, 0] = wp.where(shared_localization != 0, legacy_cars[w, side, 0], own_x)
    cars_v2[w, side, 1] = wp.where(shared_localization != 0, legacy_cars[w, side, 1], own_y)

    if wp.randf(rng) >= 0.02 * nscale:
        other_v = 1000.0 * wp.vec2(v[w, 2 * (1 - side)], v[w, 2 * (1 - side) + 1])
        pos_sigma = 15.0 * nscale
        vel_sigma = 40.0 * nscale
        cars_v2[w, side, 2] = wp.clamp(other[0] + pos_sigma * wp.randn(rng), 147.0, 2853.0)
        cars_v2[w, side, 3] = wp.clamp(other[1] + pos_sigma * wp.randn(rng), 147.0, 1853.0)
        cars_v2[w, side, 4] = wp.clamp(other_v[0] + vel_sigma * wp.randn(rng), -900.0, 900.0)
        cars_v2[w, side, 5] = wp.clamp(other_v[1] + vel_sigma * wp.randn(rng), -900.0, 900.0)
        cars_v2[w, side, 6] = 1.0
    else:
        cars_v2[w, side, 2] = -1.0
        cars_v2[w, side, 3] = -1.0
        cars_v2[w, side, 4] = 0.0
        cars_v2[w, side, 5] = 0.0
        cars_v2[w, side, 6] = 0.0


@wp.kernel(enable_backward=False)
def _detections_v2(
    q: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=int),
    values: wp.array2d(dtype=int),
    seeds: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    legacy_cars: wp.array3d(dtype=float),
    dr_params: wp.array2d(dtype=float),
    measured: wp.array4d(dtype=float),
):
    w, side, lane = wp.tid()
    t = ticks[w]
    if active[w] == 0 or not _new_frame(t):
        return
    measured[w, side, lane, 0] = -1.0
    rot = wp.rand_init(seeds[w], t * 128 + side * 64 + 33)
    shift = wp.randi(rot, 0, 32)
    stride = 2 * wp.randi(rot, 0, 16) + 1
    i = (shift + stride * lane) % 32
    own = _car_mm(q, w, side)
    other = _car_mm(q, w, 1 - side)
    k = 4 + 3 * i
    p = 1000.0 * wp.vec2(q[w, k], q[w, k + 1])
    if not _fov(own, p) or _blocked(own, p, other):
        return
    rng = wp.rand_init(seeds[w], t * 128 + side * 64 + lane)
    drop_p = dr_params[w, 4]
    nscale = dr_params[w, 5]
    if wp.randf(rng) < drop_p:
        return
    for j in range(2):
        measured[w, side, lane, j] = wp.clamp(
            p[j] + legacy_cars[w, side, j] - own[j] + 14.0 * nscale * wp.randn(rng),
            33.5,
            2966.5 - float(j) * 1000.0,
        )
    team = float(colors[w, i] - 1)
    value = float(values[w, i])
    if wp.randf(rng) < 0.04 * nscale:
        team = -1.0
    if wp.randf(rng) < 0.18 * nscale:
        value = 0.0
    measured[w, side, lane, 2] = team
    measured[w, side, lane, 3] = value


@wp.kernel(enable_backward=False)
def _referee_v2(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    flags: wp.array(dtype=int),
    active: wp.array(dtype=int),
    stall: wp.array(dtype=int),
    stats: wp.array2d(dtype=int),
    ticks: wp.array(dtype=int),
    limit: int,
    initial: wp.array2d(dtype=float),
    health: wp.array(dtype=int),
    pin_streak: wp.array2d(dtype=int),
    foul_counts: wp.array3d(dtype=int),
    step_foul_penalty: wp.array2d(dtype=float),
    live_score: wp.array2d(dtype=int),
    event_q: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=int),
    values: wp.array2d(dtype=int),
):
    w = wp.tid()
    step_foul_penalty[w, 0] = 0.0
    step_foul_penalty[w, 1] = 0.0
    if active[w] == 0:
        return
    for k in range(100):
        if not wp.isfinite(q[w, k]) or not wp.isfinite(v[w, k]):
            wp.atomic_or(health, w, 4)

    # Track instantaneous grounded goal scores for RL shaping (never exposed to policy).
    red_sc = int(0)
    white_sc = int(0)
    moved = int(0)
    for i in range(32):
        k = 4 + 3 * i
        # An early golden goal may precede the end of this 150 ms control
        # interval. Reward and referee must use the same first scoring instant.
        x = wp.where(flags[w] != 0, event_q[w, k], q[w, k])
        y = wp.where(flags[w] != 0, event_q[w, k + 1], q[w, k + 1])
        if wp.length(wp.vec2(x - initial[w, k], y - initial[w, k + 1])) > 0.1:
            moved += 1
        c = colors[w, i]
        if _scoring(x, y, c):
            if c == 1:
                red_sc += values[w, i]
            else:
                white_sc += values[w, i]
    live_score[w, 0] = red_sc
    live_score[w, 1] = white_sc
    stats[w, 1] = wp.max(stats[w, 1], moved)

    if flags[w] != 0:
        active[w] = 0
        return
    # These are contact risk proxies, not an official ruling about intent.
    p0 = wp.vec2(q[w, 0], q[w, 1])
    p1 = wp.vec2(q[w, 2], q[w, 3])
    sep = p1 - p0
    in_contact = wp.abs(sep[0]) <= 0.309 and wp.abs(sep[1]) <= 0.309
    sep_len = wp.max(wp.length(sep), 1.0e-5)
    u01 = sep / sep_len

    for side in range(2):
        k = side * 2
        dir_to_opp = wp.where(side == 0, 1.0, -1.0) * u01
        vc = wp.vec2(cmd[w, k], cmd[w, k + 1])
        vv = wp.vec2(v[w, k], v[w, k + 1])
        cmd_into = wp.dot(vc, dir_to_opp)
        vel_into = wp.dot(vv, dir_to_opp)
        if in_contact and cmd_into > 0.30 and vel_into > 0.22:
            foul_counts[w, side, 0] += 1
            step_foul_penalty[w, side] += 1.5
        if in_contact and cmd_into > 0.12:
            pin_streak[w, side] += 1
            if pin_streak[w, side] >= 4:
                foul_counts[w, side, 1] += 1
                step_foul_penalty[w, side] += 1.5
                pin_streak[w, side] = 0
        else:
            pin_streak[w, side] = 0

    # Count contact in the final control interval, but do not move the cars
    # back to their starting positions after regulation time expires.
    if ticks[w] >= limit:
        active[w] = 0
        return
    touching = wp.abs(q[w, 0] - q[w, 2]) <= 0.296 and wp.abs(q[w, 1] - q[w, 3]) <= 0.296
    for side in range(2):
        k = side * 2
        touching = (
            touching
            and wp.length(wp.vec2(v[w, k], v[w, k + 1])) < 0.008
            and wp.length(wp.vec2(cmd[w, k], cmd[w, k + 1])) > 0.05
        )
    if touching:
        stall[w] += 30
    else:
        stall[w] = 0
    if stall[w] >= 500:
        q[w, 0] = 0.2
        q[w, 1] = 1.8
        q[w, 2] = 2.8
        q[w, 3] = 0.2
        for k in range(4):
            v[w, k] = 0.0
        stall[w] = 0
        stats[w, 0] += 1
        foul_counts[w, 0, 2] += 1
        foul_counts[w, 1, 2] += 1
        step_foul_penalty[w, 0] += 1.0
        step_foul_penalty[w, 1] += 1.0
