"""Deep-vision persistent 32-piece spatial belief map with cross-modal 2D LiDAR
swept-corridor invalidation, legal inventory value redistribution, and
Value-of-Information (VOI) active-perception hotspot estimation.

Both batched CUDA Warp kernels and an exact single-robot NumPy implementation
are provided for GPU training and zero-CUDA (< 2 ms) onboard deployment.
"""
import numpy as np
import warp as wp

from win_lab.device_arena import _blocked, _fov, _new_frame
from strategy_v2.portable.belief import (
    BELIEF_SLOTS, BELIEF_DIM, SUMMARY_DIM, BeliefStateCPU, _in_goal_cpu,
)


@wp.func
def _in_goal_mm(p: wp.vec2, team: int):
    left = float(team) * 2600.0
    return (
        p[0] > left + 33.5
        and p[0] < left + 366.5
        and p[1] > 733.5
        and p[1] < 1266.5
    )


@wp.func
def _seg_chebyshev_dist(p: wp.vec2, a: wp.vec2, b: wp.vec2):
    d = b - a
    denom = wp.max(1.0, wp.dot(d, d))
    t = wp.clamp(wp.dot(p - a, d) / denom, 0.0, 1.0)
    proj = a + t * d
    return wp.max(wp.abs(p[0] - proj[0]), wp.abs(p[1] - proj[1]))


@wp.kernel(enable_backward=False)
def _update_belief_kernel(
    cars_v2: wp.array3d(dtype=float),
    detections: wp.array4d(dtype=float),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    dt_control: float,
    tracks: wp.array4d(dtype=float),
    misses: wp.array3d(dtype=int),
    prev_opp: wp.array3d(dtype=float),
    aux: wp.array3d(dtype=float),      # [W, 2, 4]: own_g_age, opp_g_age, phantom_opp, own_g_disturbed
    summary: wp.array3d(dtype=float),
):
    w, side = wp.tid()
    if active[w] == 0:
        return
    t = ticks[w]
    new_cam = _new_frame(t)
    own = wp.vec2(cars_v2[w, side, 0], cars_v2[w, side, 1])
    opp_seen = cars_v2[w, side, 6] > 0.5
    opp = wp.vec2(cars_v2[w, side, 2], cars_v2[w, side, 3])
    opp_vel = wp.vec2(cars_v2[w, side, 4], cars_v2[w, side, 5])
    home = wp.vec2(200.0 + float(side) * 2600.0, 1000.0)
    away = wp.vec2(2800.0 - float(side) * 2600.0, 1000.0)

    # 1. Age persistent tracks, decay confidence (16s tau prevents stale ghosts),
    #    and immediately erase any stale track physically overlapped by OUR OWN 300x300 mm car!
    for j in range(32):
        age = tracks[w, side, j, 4]
        if age >= 0.0:
            age = age + dt_control
            conf = tracks[w, side, j, 5] * wp.exp(-dt_control / 16.0)
            p_tr = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
            inside_self = age > 0.25 and wp.abs(p_tr[0] - own[0]) < 168.0 and wp.abs(p_tr[1] - own[1]) < 168.0
            if age > 22.0 or conf < 0.14 or inside_self:
                tracks[w, side, j, 4] = -1.0
                tracks[w, side, j, 5] = 0.0
                tracks[w, side, j, 6] = 0.0
                misses[w, side, j] = 0
            else:
                tracks[w, side, j, 4] = age
                tracks[w, side, j, 5] = conf

    # 2. Fuse new 5 Hz camera detections.
    if new_cam:
        for lane in range(32):
            dx = detections[w, side, lane, 0]
            if dx < 0.0:
                continue
            dy = detections[w, side, lane, 1]
            dteam = detections[w, side, lane, 2]
            dval = detections[w, side, lane, 3]
            best = int(-1)
            empty = int(-1)
            stale_slot = int(-1)
            oldest_age = float(-1.0)
            best_cost = float(1.0e8)
            second_cost = float(1.0e8)
            for j in range(32):
                age = tracks[w, side, j, 4]
                if age < 0.0:
                    if empty < 0:
                        empty = j
                    continue
                if age > oldest_age:
                    oldest_age = age
                    stale_slot = j
                if age < 0.001:
                    # Already matched in this camera frame.
                    continue
                dist = wp.length(wp.vec2(dx - tracks[w, side, j, 0], dy - tracks[w, side, j, 1]))
                pteam = tracks[w, side, j, 2]
                pval = tracks[w, side, j, 3]
                if dist > 95.0 or (dteam >= 0.0 and pteam >= 0.0 and dteam != pteam):
                    continue
                if dval > 0.0 and pval > 0.0 and dval != pval:
                    dist += 38.0
                if dist < best_cost:
                    second_cost = best_cost
                    best_cost = dist
                    best = j
                elif dist < second_cost:
                    second_cost = dist
            if best < 0:
                best = wp.where(empty >= 0, empty, stale_slot)
                if best < 0:
                    continue
                tracks[w, side, best, 2] = -1.0
                tracks[w, side, best, 3] = 0.0
            if dteam >= 0.0 or (second_cost - best_cost < 8.0 and tracks[w, side, best, 2] < 0.0):
                tracks[w, side, best, 2] = dteam
            if dval > 0.0 or (second_cost - best_cost < 8.0 and tracks[w, side, best, 3] <= 0.0):
                tracks[w, side, best, 3] = dval
            tracks[w, side, best, 0] = dx
            tracks[w, side, best, 1] = dy
            tracks[w, side, best, 4] = 0.0
            tracks[w, side, best, 5] = 1.0
            tracks[w, side, best, 6] = 0.0
            misses[w, side, best] = 0

        # Negative observation pruning: erase pieces clearly inside unoccluded FOV that vanished.
        for j in range(32):
            age = tracks[w, side, j, 4]
            if age > 0.001:
                p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
                occluded = opp_seen and _blocked(own, p, opp)
                if _fov(own, p) and not occluded:
                    misses[w, side, j] += 1
                    if misses[w, side, j] >= 2:
                        tracks[w, side, j, 4] = -1.0
                        tracks[w, side, j, 5] = 0.0
                        tracks[w, side, j, 6] = 0.0
                        misses[w, side, j] = 0

    # 3. Cross-modal 2D LiDAR swept-corridor invalidation & goal intrusion tracking.
    own_g_age = aux[w, side, 0] + dt_control
    opp_g_age = aux[w, side, 1] + dt_control
    phantom_opp = aux[w, side, 2] * wp.exp(-dt_control / 35.0)
    own_g_dist = aux[w, side, 3] * wp.exp(-dt_control / 20.0)

    see_home = _fov(own, home) and not (opp_seen and _blocked(own, home, opp))
    see_away = _fov(own, away) and not (opp_seen and _blocked(own, away, opp))
    if see_home or wp.length(own - home) < 620.0:
        own_g_age = 0.0
        own_g_dist = 0.0
    if see_away or wp.length(own - away) < 620.0:
        opp_g_age = 0.0
        phantom_opp = 0.0

    if opp_seen:
        has_prev = prev_opp[w, side, 0] >= 0.0
        p_prev = wp.vec2(prev_opp[w, side, 0], prev_opp[w, side, 1])
        if has_prev and wp.length(opp - p_prev) < 400.0:
            for j in range(32):
                age = tracks[w, side, j, 4]
                if age > 0.25:
                    p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
                    if _seg_chebyshev_dist(p, p_prev, opp) <= 185.0:
                        tracks[w, side, j, 6] = 1.0
                        tracks[w, side, j, 5] = tracks[w, side, j, 5] * 0.40
                        # Gently advect disturbed piece estimate along opponent push direction.
                        step = opp - p_prev
                        tracks[w, side, j, 0] = wp.clamp(p[0] + 0.65 * step[0], 33.5, 2966.5)
                        tracks[w, side, j, 1] = wp.clamp(p[1] + 0.65 * step[1], 33.5, 1966.5)
        prev_opp[w, side, 0] = opp[0]
        prev_opp[w, side, 1] = opp[1]

        # Detect opponent pushing into their own goal outside our FOV -> phantom threat.
        if not see_away:
            d_away = wp.length(opp - away)
            to_away = away - opp
            approaching_away = wp.dot(opp_vel, to_away) > 120.0 * wp.max(1.0, d_away)
            if d_away < 700.0 and (approaching_away or d_away < 480.0):
                phantom_opp = wp.min(12.0, phantom_opp + 0.42)
        # Detect opponent raiding our own goal outside our FOV.
        if not see_home:
            d_home = wp.length(opp - home)
            if d_home < 650.0:
                own_g_dist = wp.min(1.0, own_g_dist + 0.25)
                for j in range(32):
                    if tracks[w, side, j, 4] > 0.25:
                        p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
                        if _in_goal_mm(p, side):
                            tracks[w, side, j, 5] = tracks[w, side, j, 5] * 0.86
                            tracks[w, side, j, 6] = 1.0
    else:
        prev_opp[w, side, 0] = -1.0
        prev_opp[w, side, 1] = -1.0

    aux[w, side, 0] = own_g_age
    aux[w, side, 1] = opp_g_age
    aux[w, side, 2] = phantom_opp
    aux[w, side, 3] = own_g_dist

    # 4. Legal inventory-constrained value redistribution (45 pts / 16 pieces per team).
    known_val_own = float(0.0)
    known_cnt_own = float(0.0)
    known_val_opp = float(0.0)
    known_cnt_opp = float(0.0)
    for j in range(32):
        age = tracks[w, side, j, 4]
        conf = tracks[w, side, j, 5]
        if age >= 0.0 and conf >= 0.45:
            tm = tracks[w, side, j, 2]
            val = tracks[w, side, j, 3]
            if val > 0.0 and tm >= 0.0:
                if int(tm) == side:
                    known_val_own += val
                    known_cnt_own += 1.0
                else:
                    known_val_opp += val
                    known_cnt_opp += 1.0

    rem_mean_own = wp.clamp((45.0 - known_val_own) / wp.max(1.0, 16.0 - known_cnt_own), 0.9, 5.5)
    rem_mean_opp = wp.clamp((45.0 - known_val_opp) / wp.max(1.0, 16.0 - known_cnt_opp), 0.9, 5.5)
    rem_mean_any = 0.5 * (rem_mean_own + rem_mean_opp)

    # 5. Compute per-track EV and global + VOI summary.
    own_g_ev = float(0.0)
    opp_g_ev = float(0.0)
    fresh_cnt = float(0.0)
    total_cnt = float(0.0)
    unk_cnt = float(0.0)
    center_cnt = float(0.0)
    voi_mid = float(0.0)
    voi_north = float(0.0)
    voi_south = float(0.0)
    voi_dist = float(0.0)

    for j in range(32):
        age = tracks[w, side, j, 4]
        if age < 0.0:
            tracks[w, side, j, 7] = 0.0
            tracks[w, side, j, 8] = 0.0
            continue
        p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
        tm = tracks[w, side, j, 2]
        val = tracks[w, side, j, 3]
        conf = tracks[w, side, j, 5]
        dist_flag = tracks[w, side, j, 6]
        if tm < 0.0:
            ev_o = 0.5 * wp.where(val > 0.0, val, rem_mean_any)
            ev_e = ev_o
        elif int(tm) == side:
            ev_o = wp.where(val > 0.0, val, rem_mean_own)
            ev_e = 0.0
        else:
            ev_o = 0.0
            ev_e = wp.where(val > 0.0, val, rem_mean_opp)
        tracks[w, side, j, 7] = ev_o
        tracks[w, side, j, 8] = ev_e

        total_cnt += 1.0
        if age <= 0.5:
            fresh_cnt += 1.0
        if tm < 0.0 or val <= 0.0:
            unk_cnt += 1.0
        if wp.abs(p[0] - 1500.0) < 420.0 and wp.abs(p[1] - 1000.0) < 420.0:
            center_cnt += 1.0
        if _in_goal_mm(p, side):
            own_g_ev += ev_o * conf
        if _in_goal_mm(p, 1 - side):
            opp_g_ev += ev_e * conf

        # VOI contribution per region: stale or unknown or disturbed high-value pieces.
        uncert = (1.0 - conf) + wp.where(val <= 0.0, 0.35, 0.0) + 0.8 * dist_flag
        weight = (ev_o + ev_e) * uncert
        if wp.abs(p[0] - 1500.0) < 550.0 and wp.abs(p[1] - 1000.0) < 420.0:
            voi_mid += weight
        if p[1] < 700.0:
            voi_north += weight
        if p[1] > 1300.0:
            voi_south += weight
        if dist_flag > 0.5:
            voi_dist += ev_o + ev_e

    # Missing high-value pieces globally raise midfield / enemy goal VOI.
    missing_pool = wp.max(0.0, 32.0 - total_cnt) / 32.0
    voi_opp_goal = wp.clamp(opp_g_age / 14.0 + phantom_opp / 6.0 + 0.4 * missing_pool, 0.0, 3.0)
    voi_own_goal = wp.clamp(own_g_age / 20.0 + 1.5 * own_g_dist, 0.0, 3.0)
    voi_mid = wp.clamp(voi_mid / 18.0 + 0.9 * missing_pool, 0.0, 3.0)
    voi_north = wp.clamp(voi_north / 14.0, 0.0, 3.0)
    voi_south = wp.clamp(voi_south / 14.0, 0.0, 3.0)
    voi_dist = wp.clamp(voi_dist / 12.0, 0.0, 3.0)

    est_opp_g = opp_g_ev + 0.55 * phantom_opp
    summary[w, side, 0] = own_g_ev
    summary[w, side, 1] = est_opp_g
    summary[w, side, 2] = own_g_ev - est_opp_g
    summary[w, side, 3] = fresh_cnt
    summary[w, side, 4] = total_cnt
    summary[w, side, 5] = unk_cnt / wp.max(1.0, total_cnt)
    summary[w, side, 6] = center_cnt
    summary[w, side, 7] = own_g_age
    summary[w, side, 8] = opp_g_age
    summary[w, side, 9] = phantom_opp
    summary[w, side, 10] = voi_opp_goal
    summary[w, side, 11] = voi_own_goal
    summary[w, side, 12] = voi_mid
    summary[w, side, 13] = voi_north
    summary[w, side, 14] = voi_south
    summary[w, side, 15] = voi_dist


class BeliefStateGPU:
    """Batched CUDA persistent belief map for W parallel arenas, 2 sides each."""

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.n = int(nworld)
        self.tracks = wp.zeros((self.n, 2, BELIEF_SLOTS, BELIEF_DIM), dtype=float, device=self.dev)
        self.misses = wp.zeros((self.n, 2, BELIEF_SLOTS), dtype=int, device=self.dev)
        self.prev_opp = wp.full((self.n, 2, 2), -1.0, dtype=float, device=self.dev)
        self.aux = wp.zeros((self.n, 2, 4), dtype=float, device=self.dev)
        self.summary = wp.zeros((self.n, 2, SUMMARY_DIM), dtype=float, device=self.dev)
        self.reset()

    def reset(self):
        self.tracks.zero_()
        # Mark all 32 slots inactive via age_s = -1.
        arr = np.zeros((self.n, 2, BELIEF_SLOTS, BELIEF_DIM), dtype=np.float32)
        arr[..., 2] = -1.0
        arr[..., 4] = -1.0
        self.tracks.assign(arr)
        self.misses.zero_()
        self.prev_opp.fill_(-1.0)
        self.aux.zero_()
        self.summary.zero_()

    def update(self, cars_v2, detections, ticks, active, dt_control: float = 0.15):
        wp.launch(
            _update_belief_kernel,
            (self.n, 2),
            [
                cars_v2, detections, ticks, active, float(dt_control),
                self.tracks, self.misses, self.prev_opp, self.aux, self.summary,
            ],
            device=self.dev,
        )
        return self.tracks, self.summary
