"""12-skill 4-face locked-heading mecanum tactical library (GPU Warp + CPU NumPy).

Exploits 300x300 mm square four-face pushing geometry without chassis rotation:
  0  return_x            - horizontal whole-strip delivery into own goal
  1  wall_slide_return   - vertical slide along own short wall straight into goal
  2  l_combo_score       - zero-turn 2-phase L-shaped combo (vertical -> horizontal)
  3  exile_clear         - deep clear of enemy goal pieces to far long wall / midfield
  4  king_exile          - surgical burial of enemy high-value pieces on long walls
  5  stage_buzzer_beater - mid-game protected staging + endgame unrecoverable strike
  6  tempo_intercept     - LiDAR velocity-predicted strip interception ahead of rival
  7  shadow_guard        - dynamic legal corridor denial shadowing rival approach
  8  active_recon_raid   - Value-of-Information (VOI) guided dual-purpose recon/push
  9  scatter_split       - directional splitting of dense mixed midfield clutter
  10 gold_blitz          - 60s Golden Goal minimum-ETA any-piece legal sprint
  11 gold_spoil          - 60s Golden Goal counter-intercept if rival blitzes faster
"""
import warp as wp

from strategy_v2.belief import _in_goal_mm
from strategy_v2.portable.skills import (
    SKILL_NAMES, N_SKILLS, SKILL_ID, LOCAL_CANDS, WAYPOINTS, AFF_DIM, BAD_SCORE, SkillLibraryCPU,
)


@wp.func
def _dist_goal_mm(p: wp.vec2, team: int):
    left = float(team) * 2600.0
    dx = wp.max(0.0, wp.max(left + 40.0 - p[0], p[0] - left - 360.0))
    dy = wp.max(0.0, wp.max(740.0 - p[1], p[1] - 1260.0))
    return wp.length(wp.vec2(dx, dy))


@wp.func
def _axis_vec(u: float, v: float, axis: int):
    if axis == 0:
        return wp.vec2(u, v)
    return wp.vec2(v, u)


@wp.func
def _seg_blocked_car(a: wp.vec2, b: wp.vec2, enemy: wp.vec2, pad: float):
    if enemy[0] < 0.0:
        return False
    off = a - enemy
    step = b - a
    if wp.abs(off[0]) < pad and wp.abs(off[1]) < pad and wp.dot(step, off) >= 0.0 and wp.length(b - enemy) > wp.length(off) + 1.0:
        return False
    near = float(0.0)
    far = float(1.0)
    for k in range(2):
        if wp.abs(step[k]) < 0.001:
            if wp.abs(off[k]) >= pad:
                return False
        else:
            lo = (-pad - off[k]) / step[k]
            hi = (pad - off[k]) / step[k]
            near = wp.max(near, wp.min(lo, hi))
            far = wp.min(far, wp.max(lo, hi))
    return near <= far


@wp.func
def _seg_point_dist(point: wp.vec2, a: wp.vec2, b: wp.vec2):
    d = b - a
    t = wp.clamp(wp.dot(point - a, d) / wp.max(1.0, wp.dot(d, d)), 0.0, 1.0)
    return wp.length(point - a - t * d)


@wp.func
def _voi_along_segment(a: wp.vec2, b: wp.vec2, side: int, summary: wp.array3d(dtype=float), w: int):
    """Estimate visual information gain along transit segment a->b from 6 VOI hotspots."""
    away = wp.vec2(2800.0 - float(side) * 2600.0, 1000.0)
    home = wp.vec2(200.0 + float(side) * 2600.0, 1000.0)
    mid = wp.vec2(1500.0, 1000.0)
    north = wp.vec2(1500.0, 420.0)
    south = wp.vec2(1500.0, 1580.0)
    gain = float(0.0)
    if _seg_point_dist(away, a, b) < 1150.0:
        gain += summary[w, side, 10]
    if _seg_point_dist(home, a, b) < 1150.0:
        gain += summary[w, side, 11]
    if _seg_point_dist(mid, a, b) < 1050.0:
        gain += 0.6 * summary[w, side, 12]
    if _seg_point_dist(north, a, b) < 1000.0:
        gain += 0.5 * summary[w, side, 13]
    if _seg_point_dist(south, a, b) < 1000.0:
        gain += 0.5 * summary[w, side, 14]
    return gain


@wp.kernel(enable_backward=False)
def _eval_skill_candidates(
    cars_v2: wp.array3d(dtype=float),
    tracks: wp.array4d(dtype=float),
    summary: wp.array3d(dtype=float),
    opp_kin: wp.array3d(dtype=float),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    golden: int,
    cand_score: wp.array3d(dtype=float),     # [W, 2, 12*64]
    cand_route: wp.array4d(dtype=float),     # [W, 2, 12*64, 12] (6 waypoints x 2)
    cand_aff: wp.array4d(dtype=float),       # [W, 2, 12*64, 6]
    cand_pphase: wp.array3d(dtype=int),      # [W, 2, 12*64]
):
    w, side, idx = wp.tid()
    s_id = idx // LOCAL_CANDS
    lc = idx % LOCAL_CANDS
    cand_score[w, side, idx] = BAD_SCORE
    cand_aff[w, side, idx, 0] = 0.0
    if active[w] == 0:
        return

    now = float(ticks[w]) * 0.005
    limit_s = wp.where(golden != 0, 60.0, 120.0)
    rem = limit_s - now
    if rem <= 0.15:
        return

    me = wp.vec2(cars_v2[w, side, 0], cars_v2[w, side, 1])
    opp_valid = opp_kin[w, side, 0] >= 0.0 and opp_kin[w, side, 4] < 1.8
    opp = wp.where(opp_valid, wp.vec2(opp_kin[w, side, 0], opp_kin[w, side, 1]), wp.vec2(-1000.0, -1000.0))
    opp_vel = wp.where(opp_valid, wp.vec2(opp_kin[w, side, 2], opp_kin[w, side, 3]), wp.vec2(0.0, 0.0))
    opp_pred = wp.vec2(
        wp.clamp(opp[0] + 1.5 * opp_vel[0], 150.0, 2850.0),
        wp.clamp(opp[1] + 1.5 * opp_vel[1], 150.0, 1850.0),
    )

    home_x = 200.0 + 2600.0 * float(side)
    away_x = 3000.0 - home_x
    home_dir = wp.where(side == 0, -1.0, 1.0)
    home_center = wp.vec2(home_x, 1000.0)
    away_center = wp.vec2(away_x, 1000.0)

    # Golden goal skills 10/11 only in golden mode (or fallback); standard skills usable anytime.
    if golden == 0 and (s_id == 10 or s_id == 11):
        return

    # --- Skill 7: shadow_guard (dynamic legal corridor denial — only when actually defending a lead!) ---
    if s_id == 7:
        if lc >= 4 or golden != 0 or now < 78.0:
            return
        own_g = summary[w, side, 0]
        margin = summary[w, side, 2]
        if own_g < 1.5 or margin < 0.8 or not opp_valid:
            return
        d_opp_h = wp.length(opp - home_center)
        if d_opp_h > 1450.0:
            return
        guard_x = wp.where(side == 0, 540.0, 2460.0)
        if lc == 0:
            pred_y = wp.clamp(opp[1] + 0.65 * opp_vel[1], 560.0, 1440.0)
            target = wp.vec2(guard_x, pred_y)
        elif lc == 1:
            target = wp.vec2(guard_x, 760.0)
        elif lc == 2:
            target = wp.vec2(guard_x, 1240.0)
        else:
            target = wp.vec2(guard_x, 1000.0)
        if wp.length(target - opp) < 380.0:
            off_y = wp.where(target[1] >= opp[1], 1.0, -1.0)
            target = wp.vec2(guard_x, wp.clamp(opp[1] + off_y * 400.0, 300.0, 1700.0))
        r0 = wp.vec2(target[0], me[1])
        if _seg_blocked_car(me, r0, opp, 325.0) or _seg_blocked_car(r0, target, opp, 325.0):
            r0 = wp.vec2(me[0], target[1])
            if _seg_blocked_car(me, r0, opp, 325.0) or _seg_blocked_car(r0, target, opp, 325.0):
                return
        dist = wp.length(me - r0) + wp.length(r0 - target)
        eta = 1.20 + dist / 650.0  # minimum 1.2s hold dwell prevents zero-eta spam
        if eta > rem:
            return
        threat = wp.clamp((1450.0 - d_opp_h) / 950.0, 0.1, 1.4)
        late_boost = wp.where(now > 96.0, 1.4, 0.85)
        sc = (late_boost * (0.40 * wp.min(10.0, own_g) * threat)) / (0.85 + 0.35 * eta)
        cand_score[w, side, idx] = sc
        for k in range(6):
            pt = wp.where(k == 0, r0, target)
            cand_route[w, side, idx, 2 * k] = pt[0]
            cand_route[w, side, idx, 2 * k + 1] = pt[1]
        cand_pphase[w, side, idx] = 5
        cand_aff[w, side, idx, 0] = 1.0
        cand_aff[w, side, idx, 1] = 0.35 * own_g * threat
        cand_aff[w, side, idx, 2] = 2.5 * threat
        cand_aff[w, side, idx, 3] = _voi_along_segment(me, target, side, summary, w)
        cand_aff[w, side, idx, 4] = eta
        cand_aff[w, side, idx, 5] = wp.where(wp.length(target - opp) < 420.0, 0.35, 0.05)
        return

    # --- Skill 8: active_recon_raid (VOI-guided camera skim to high-uncertainty / threat zones) ---
    if s_id == 8:
        if lc >= 8:
            return
        target = away_center
        voi_val = summary[w, side, 10]
        is_enemy_probe = int(0)
        if lc == 0:
            # Close enemy goal north corner: full camera view of enemy goal + instant exile_clear entry!
            target = wp.vec2(wp.where(side == 0, 2550.0, 450.0), 560.0)
            voi_val = 1.35 * summary[w, side, 10] + 0.35 * summary[w, side, 9]
            is_enemy_probe = 1
        elif lc == 1:
            target = wp.vec2(wp.where(side == 0, 2550.0, 450.0), 1440.0)
            voi_val = 1.35 * summary[w, side, 10] + 0.35 * summary[w, side, 9]
            is_enemy_probe = 1
        elif lc == 2:
            target = wp.vec2(wp.where(side == 0, 750.0, 2250.0), 1000.0)
            voi_val = 1.10 * summary[w, side, 11]
        elif lc == 3:
            target = wp.vec2(1500.0, 1000.0)
            voi_val = summary[w, side, 12]
        elif lc == 4:
            target = wp.vec2(1500.0, 520.0)
            voi_val = 0.85 * summary[w, side, 13]
        elif lc == 5:
            target = wp.vec2(1500.0, 1480.0)
            voi_val = 0.85 * summary[w, side, 14]
        elif lc == 6:
            target = wp.vec2(away_x, 540.0)
            voi_val = 1.25 * summary[w, side, 10] + 0.45 * summary[w, side, 9]
            is_enemy_probe = 1
        else:
            target = wp.vec2(away_x, 1460.0)
            voi_val = 1.25 * summary[w, side, 10] + 0.45 * summary[w, side, 9]
            is_enemy_probe = 1
        if wp.length(me - target) < 220.0:
            return
        r0 = wp.vec2(target[0], me[1])
        if _seg_blocked_car(me, r0, opp, 320.0) or _seg_blocked_car(r0, target, opp, 320.0):
            r0 = wp.vec2(me[0], target[1])
            if _seg_blocked_car(me, r0, opp, 320.0) or _seg_blocked_car(r0, target, opp, 320.0):
                return
        dist = wp.length(me - r0) + wp.length(r0 - target)
        eta = 0.55 + dist / 650.0
        if eta > rem:
            return
        seg_voi = voi_val + 0.20 * _voi_along_segment(me, target, side, summary, w)
        # Calibrated to pts/s scale: only beats scoring when blind or when LiDAR flags real enemy goal scoring!
        blind_boost = wp.where(summary[w, side, 4] < 3.0, 3.0, wp.where(summary[w, side, 3] < 2.0, 1.2, 0.0))
        threat_boost = wp.where(is_enemy_probe == 1 and summary[w, side, 9] >= 1.5, 0.90 * summary[w, side, 9], 0.0)
        sc = (0.55 * seg_voi + blind_boost + threat_boost) / (0.75 + 0.45 * eta)
        cand_score[w, side, idx] = sc
        for k in range(6):
            pt = wp.where(k == 0, r0, target)
            cand_route[w, side, idx, 2 * k] = pt[0]
            cand_route[w, side, idx, 2 * k + 1] = pt[1]
        cand_pphase[w, side, idx] = 5
        cand_aff[w, side, idx, 0] = 1.0
        cand_aff[w, side, idx, 1] = 0.4 * summary[w, side, 9]
        cand_aff[w, side, idx, 2] = 0.0
        cand_aff[w, side, idx, 3] = wp.min(4.0, seg_voi)
        cand_aff[w, side, idx, 4] = eta
        cand_aff[w, side, idx, 5] = 0.05
        return

    # --- Piece-anchored pushing skills (0, 1, 2, 3, 4, 5, 6, 9, 10, 11) ---
    anchor = lc % 32
    variant = lc // 32  # 0 or 1
    a_age = tracks[w, side, anchor, 4]
    a_conf = tracks[w, side, anchor, 5]
    if a_age < 0.0 or a_conf < 0.14:
        return
    ax = tracks[w, side, anchor, 0]
    ay = tracks[w, side, anchor, 1]
    a_ev_own = tracks[w, side, anchor, 7]
    a_ev_opp = tracks[w, side, anchor, 8]

    # --- Skill 2: l_combo_score (variant 0: zero-turn 2-phase L-combo; variant 1: fast 1-step align to goal Y-band) ---
    if s_id == 2:
        if a_ev_own < 0.5 or (ay > 760.0 and ay < 1240.0):
            return
        if (side == 0 and ax < 380.0) or (side == 1 and ax > 2620.0):
            return
        sign_y = wp.where(ay < 1000.0, 1.0, -1.0)
        target_y = 1000.0 - sign_y * 50.0
        lane_x = wp.clamp(wp.round(ax / 65.0) * 65.0, 420.0, 2580.0)
        rear_y = float(1.0e6)
        for j in range(32):
            if tracks[w, side, j, 4] < 0.0 or tracks[w, side, j, 5] < 0.14:
                continue
            px = tracks[w, side, j, 0]
            py = tracks[w, side, j, 1]
            raw_s1 = py - sign_y * 215.0
            if raw_s1 < 150.0 or raw_s1 > 1850.0:
                continue
            if wp.abs(px - lane_x) <= 155.0 and sign_y * py < sign_y * target_y - 20.0:
                if sign_y * py >= sign_y * ay - 160.0:
                    rear_y = wp.min(rear_y, sign_y * py)
        if rear_y > 1.0e5:
            return
        s1_y = sign_y * (rear_y - 215.0)
        if s1_y < 150.0 or s1_y > 1850.0:
            return
        e1_y = wp.clamp(target_y - sign_y * 183.5, 150.0, 1850.0)
        if sign_y * (e1_y - s1_y) < 50.0:
            return
        p1_start = wp.vec2(lane_x, s1_y)
        p1_end = wp.vec2(lane_x, e1_y)
        if _seg_blocked_car(p1_start, p1_end, opp, 315.0):
            return
        r0 = wp.vec2(p1_start[0], me[1])
        if _seg_blocked_car(me, r0, opp, 315.0) or _seg_blocked_car(r0, p1_start, opp, 315.0):
            r0 = wp.vec2(me[0], p1_start[1])
            if _seg_blocked_car(me, r0, opp, 315.0) or _seg_blocked_car(r0, p1_start, opp, 315.0):
                return

        if variant == 1:
            # Fast 1-step corridor align (vertical push into [733.5, 1266.5] ready for return_x!)
            path_len = wp.length(me - r0) + wp.length(r0 - p1_start) + 1.15 * wp.length(p1_start - p1_end)
            eta = 0.45 + path_len / 650.0
            if eta > rem:
                return
            aligned_own = float(0.0)
            aligned_opp = float(0.0)
            for j in range(32):
                if tracks[w, side, j, 4] < 0.0 or tracks[w, side, j, 5] < 0.14:
                    continue
                p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
                if (wp.abs(p[0] - lane_x) <= 155.0
                        and sign_y * p[1] >= sign_y * s1_y + 145.0
                        and sign_y * p[1] <= sign_y * e1_y + 185.0):
                    cf = tracks[w, side, j, 5]
                    if p[1] < 733.5 or p[1] > 1266.5:
                        aligned_own += tracks[w, side, j, 7] * cf
                        aligned_opp += tracks[w, side, j, 8] * cf
            if aligned_own < 0.8:
                return
            voi = _voi_along_segment(me, p1_end, side, summary, w)
            net_al = aligned_own - 0.35 * aligned_opp
            sc = (0.45 * net_al + 0.12 * voi) / (0.85 + 0.55 * eta)
            if golden != 0:
                sc = (2.2 * wp.min(1.0, aligned_own)) / (0.55 + eta)
            cand_score[w, side, idx] = sc
            cand_route[w, side, idx, 0] = r0[0]
            cand_route[w, side, idx, 1] = r0[1]
            cand_route[w, side, idx, 2] = p1_start[0]
            cand_route[w, side, idx, 3] = p1_start[1]
            cand_route[w, side, idx, 4] = p1_end[0]
            cand_route[w, side, idx, 5] = p1_end[1]
            cand_route[w, side, idx, 6] = p1_end[0]
            cand_route[w, side, idx, 7] = p1_end[1]
            cand_route[w, side, idx, 8] = p1_end[0]
            cand_route[w, side, idx, 9] = p1_end[1]
            cand_route[w, side, idx, 10] = p1_end[0]
            cand_route[w, side, idx, 11] = p1_end[1]
            cand_pphase[w, side, idx] = 2
            cand_aff[w, side, idx, 0] = 1.0
            cand_aff[w, side, idx, 1] = 0.5 * net_al
            cand_aff[w, side, idx, 2] = 0.0
            cand_aff[w, side, idx, 3] = voi
            cand_aff[w, side, idx, 4] = eta
            cand_aff[w, side, idx, 5] = wp.where(opp_valid and _seg_point_dist(opp, p1_start, p1_end) < 420.0, 0.4, 0.05)
            return

        # Variant 0: Full tight zero-turn 2-phase L-combo straight into own goal!
        x_behind = wp.clamp(lane_x - home_dir * 215.0, 150.0, 2850.0)
        if wp.abs(x_behind - lane_x) < 185.0:
            return
        piv1 = wp.vec2(x_behind, e1_y)
        piv2 = wp.vec2(x_behind, target_y)
        e2_x = wp.clamp(home_x - home_dir * 183.5, 150.0, 2850.0)
        p2_end = wp.vec2(e2_x, target_y)
        if (_seg_blocked_car(p1_end, piv1, opp, 315.0)
                or _seg_blocked_car(piv1, piv2, opp, 315.0)
                or _seg_blocked_car(piv2, p2_end, opp, 315.0)):
            return
        path_len = (wp.length(me - r0) + wp.length(r0 - p1_start)
                    + 1.15 * wp.length(p1_start - p1_end)
                    + wp.length(p1_end - piv1) + wp.length(piv1 - piv2)
                    + 1.15 * wp.length(piv2 - p2_end))
        eta = 0.65 + path_len / 650.0
        if eta > rem:
            return

        own_del = float(0.0)
        opp_del = float(0.0)
        protect = float(0.0)
        gold_p = float(0.0)
        for j in range(32):
            if tracks[w, side, j, 4] < 0.0 or tracks[w, side, j, 5] < 0.14:
                continue
            p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
            cf = tracks[w, side, j, 5]
            ow = tracks[w, side, j, 7] * cf
            ew = tracks[w, side, j, 8] * cf
            # Pieces swept in Phase 1 vertical strip -> moved to target_y -> swept in Phase 2 into goal.
            in_p1 = (wp.abs(p[0] - lane_x) <= 155.0
                     and sign_y * p[1] >= sign_y * s1_y + 145.0
                     and sign_y * p[1] <= sign_y * e1_y + 185.0)
            in_p2 = (wp.abs(p[1] - target_y) <= 155.0
                     and home_dir * p[0] >= home_dir * x_behind + 145.0
                     and home_dir * p[0] <= home_dir * e2_x + 185.0)
            if in_p1 or in_p2:
                pp = wp.vec2(home_x, target_y)
                own_del += ow * (float(_in_goal_mm(pp, side)) - float(_in_goal_mm(p, side)))
                opp_del += ew * (float(_in_goal_mm(pp, 1 - side)) - float(_in_goal_mm(p, 1 - side)))
                if _in_goal_mm(p, side) and not _in_goal_mm(pp, side):
                    protect += ow
                if _in_goal_mm(pp, side) and not _in_goal_mm(p, side) and ow > 0.35:
                    gold_p += cf
        if own_del < 0.6:
            return
        voi = _voi_along_segment(me, p2_end, side, summary, w)
        net_delta = own_del - opp_del - 0.8 * protect
        sc = (1.35 * net_delta + 0.20 * voi) / (0.65 + 0.40 * eta)
        if golden != 0:
            sc = (12.0 * wp.min(1.0, gold_p)) / (0.35 + eta)
        cand_score[w, side, idx] = sc
        cand_route[w, side, idx, 0] = r0[0]
        cand_route[w, side, idx, 1] = r0[1]
        cand_route[w, side, idx, 2] = p1_start[0]
        cand_route[w, side, idx, 3] = p1_start[1]
        cand_route[w, side, idx, 4] = p1_end[0]
        cand_route[w, side, idx, 5] = p1_end[1]
        cand_route[w, side, idx, 6] = piv1[0]
        cand_route[w, side, idx, 7] = piv1[1]
        cand_route[w, side, idx, 8] = piv2[0]
        cand_route[w, side, idx, 9] = piv2[1]
        cand_route[w, side, idx, 10] = p2_end[0]
        cand_route[w, side, idx, 11] = p2_end[1]
        cand_pphase[w, side, idx] = 2
        cand_aff[w, side, idx, 0] = 1.0
        cand_aff[w, side, idx, 1] = net_delta
        cand_aff[w, side, idx, 2] = 0.0
        cand_aff[w, side, idx, 3] = voi
        cand_aff[w, side, idx, 4] = eta
        cand_aff[w, side, idx, 5] = wp.where(opp_valid and _seg_point_dist(opp, piv2, p2_end) < 420.0, 0.4, 0.05)
        return

    # --- Single-strip 4-face skills: 0, 1, 3, 4, 5, 6, 9, 10, 11 ---
    axis = int(0)
    lane = float(1000.0)
    sign = float(1.0)
    dest = float(1000.0)
    is_gold_mode = (s_id == 10 or s_id == 11)

    if s_id == 0:  # return_x
        if ay < 660.0 or ay > 1340.0 or _in_goal_mm(wp.vec2(ax, ay), side):
            return
        axis = 0
        lane = wp.clamp(wp.round(ay / 55.0) * 55.0, 770.0, 1230.0)
        sign = home_dir
        dest = wp.where(variant == 0, home_x, home_x - home_dir * 45.0)
    elif s_id == 1:  # wall_slide_return (vertical push along OWN short wall straight into goal!)
        in_own_x = wp.where(side == 0, ax > 42.0 and ax < 358.0, ax > 2642.0 and ax < 2958.0)
        if not in_own_x or (ay > 733.5 and ay < 1266.5):
            return
        axis = 1
        lane = wp.where(side == 0, 185.0, 2815.0)
        sign = wp.where(ay < 1000.0, 1.0, -1.0)
        dest = wp.where(variant == 0, 1000.0 - sign * 50.0, 1000.0 + sign * 40.0)
    elif s_id == 3:  # exile_clear (both vertical exit directions: deep long-wall burial OR fast endgame clear)
        if not _in_goal_mm(wp.vec2(ax, ay), 1 - side):
            return
        axis = 1
        lane = wp.clamp(wp.round(ax / 60.0) * 60.0, 185.0, 2815.0)
        sign = wp.where(variant == 0, -1.0, 1.0)
        # In the last 14s, quick-clear 250 mm outside goal for speed; otherwise bury deep against long wall!
        deep_dest = wp.where(sign > 0.0, 1955.0, 45.0)
        fast_dest = wp.where(sign > 0.0, 1520.0, 480.0)
        dest = wp.where(rem < 14.0, fast_dest, deep_dest)
    elif s_id == 4:  # king_exile (hunt enemy high-value pieces & bury on north/south long wall)
        if a_ev_opp < 2.8 or wp.min(ay, 2000.0 - ay) < 115.0:
            return
        axis = 1
        lane = wp.clamp(wp.round(ax / 65.0) * 65.0, 210.0, 2790.0)
        sign = wp.where(variant == 0, -1.0, 1.0)
        dest = wp.where(sign > 0.0, 1958.0, 42.0)
    elif s_id == 5:  # stage_buzzer_beater
        if now < 82.0:
            # Mid-game protected staging outside own goal (corridor staging or short-wall flank staging).
            if _in_goal_mm(wp.vec2(ax, ay), side) or a_ev_own < 0.7:
                return
            if variant == 0:
                # Stage in own corridor just outside goal at x = 580 / 2420.
                if ay < 680.0 or ay > 1320.0:
                    return
                axis = 0
                lane = wp.clamp(wp.round(ay / 60.0) * 60.0, 780.0, 1220.0)
                sign = home_dir
                dest = wp.where(side == 0, 560.0, 2440.0)
                if (dest - ax) * sign < 90.0:
                    return
            else:
                # Stage along own short-wall flank at y = 520 / 1480 ready for instant wall_slide_return.
                if ay > 740.0 and ay < 1260.0:
                    return
                axis = 0
                lane = wp.clamp(wp.round(ay / 75.0) * 75.0, 220.0, 1780.0)
                sign = home_dir
                dest = wp.where(side == 0, 210.0, 2790.0)
                if (dest - ax) * sign < 90.0:
                    return
        else:
            # Endgame buzzer-beater (t >= 88s): slam staged pieces in (horizontal OR wall-slide) or late clear!
            in_own_x = wp.where(side == 0, ax > 42.0 and ax < 358.0, ax > 2642.0 and ax < 2958.0)
            if variant == 0 and ay >= 660.0 and ay <= 1340.0 and not _in_goal_mm(wp.vec2(ax, ay), side):
                axis = 0
                lane = wp.clamp(wp.round(ay / 55.0) * 55.0, 770.0, 1230.0)
                sign = home_dir
                dest = home_x
            elif variant == 1 and in_own_x and (ay <= 733.5 or ay >= 1266.5):
                axis = 1
                lane = wp.where(side == 0, 185.0, 2815.0)
                sign = wp.where(ay < 1000.0, 1.0, -1.0)
                dest = 1000.0
            else:
                return
    elif s_id == 6:  # tempo_intercept (LiDAR-predicted enemy target interception)
        if not opp_valid:
            return
        p_anc = wp.vec2(ax, ay)
        if _seg_point_dist(p_anc, opp, opp_pred) > 360.0 and wp.length(p_anc - opp_pred) > 380.0:
            return
        if a_ev_opp < 0.8 and a_ev_own < 0.8:
            return
        axis = 1
        lane = wp.clamp(wp.round(ax / 70.0) * 70.0, 240.0, 2760.0)
        sign = wp.where(variant == 0, -1.0, 1.0)
        dest = wp.where(sign > 0.0, 1780.0, 220.0)
    elif s_id == 9:  # scatter_split (break dense midfield clusters toward our advantage)
        if wp.abs(ax - 1500.0) > 480.0 or wp.abs(ay - 1000.0) > 420.0:
            return
        axis = 1
        lane = wp.clamp(wp.round(ax / 75.0) * 75.0, 950.0, 2050.0)
        sign = wp.where(variant == 0, -1.0, 1.0)
        dest = wp.where(sign > 0.0, 1520.0, 480.0)
    elif s_id == 10:  # gold_blitz (minimum-ETA legal first score — full strip OR fast anchor-cut sprint!)
        if a_ev_own < 0.35 or _in_goal_mm(wp.vec2(ax, ay), side):
            return
        in_own_x = wp.where(side == 0, ax > 42.0 and ax < 358.0, ax > 2642.0 and ax < 2958.0)
        if ay >= 675.0 and ay <= 1325.0:
            axis = 0
            lane = wp.clamp(ay, 770.0, 1230.0)
            sign = home_dir
            dest = wp.where(side == 0, 230.0, 2770.0)  # variant 0=full strip, variant 1=anchor-cut fastest blitz!
        elif variant == 1 and in_own_x and (ay < 733.5 or ay > 1266.5):
            axis = 1
            lane = wp.where(side == 0, 185.0, 2815.0)
            sign = wp.where(ay < 1000.0, 1.0, -1.0)
            dest = wp.where(sign > 0.0, 820.0, 1180.0)
        else:
            return
    elif s_id == 11:  # gold_spoil (only spoil when rival is visibly near scoring inside their half!)
        if not opp_valid or a_ev_opp < 0.35 or ay < 680.0 or ay > 1320.0:
            return
        # Never waste t=0 spoiling midfield when we can blitz directly; only spoil imminent rival finish!
        if wp.length(opp - away_center) > 1550.0 or wp.length(wp.vec2(ax, ay) - opp_pred) > 480.0:
            return
        axis = 1
        lane = wp.clamp(ax, 250.0, 2750.0)
        sign = wp.where(variant == 0, -1.0, 1.0)
        dest = wp.where(sign > 0.0, 1480.0, 520.0)
    else:
        return

    length = wp.where(axis == 0, 3000.0, 2000.0)
    front = sign * dest
    rear = float(1.0e6)
    for j in range(32):
        if tracks[w, side, j, 4] < 0.0 or tracks[w, side, j, 5] < 0.14:
            continue
        p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
        # Ignore pieces trapped inside the unenterable 365 mm wall dead-zone behind push direction!
        raw_entry = p[axis] - sign * 215.0
        if raw_entry < 150.0 or raw_entry > length - 150.0:
            continue
        u = sign * p[axis]
        if wp.abs(p[1 - axis] - lane) <= 168.0 and u < front - 14.0:
            if (s_id == 0 or s_id == 10) and variant == 1 and u < sign * wp.where(axis == 0, ax, ay) - 10.0:
                continue
            rear = wp.min(rear, u)
    if rear > 1.0e5:
        return

    s_coord = sign * (rear - 215.0)
    if s_coord < 150.0 or s_coord > length - 150.0:
        return
    e_coord = wp.clamp(dest - sign * 183.5, 150.0, length - 150.0)
    if sign * (e_coord - s_coord) < 50.0:
        return
    start = _axis_vec(s_coord, lane, axis)
    end = _axis_vec(e_coord, lane, axis)
    if _seg_blocked_car(start, end, opp, 315.0):
        return

    # Enter behind strip via nearer legal flank — use direct diagonal mecanum strafe when already outside flank!
    lane_size = wp.where(axis == 0, 2000.0, 3000.0)
    flank_dir = wp.where(me[1 - axis] >= lane, 1.0, -1.0)
    r0 = me
    r1 = me
    ok = int(0)
    for attempt in range(2):
        skirt = wp.clamp(lane + flank_dir * wp.where(attempt == 0, 1.0, -1.0) * 355.0, 150.0, lane_size - 150.0)
        vb = _axis_vec(s_coord, skirt, axis)
        if sign * (me[axis] - s_coord) < 30.0:
            va = me
            vb = _axis_vec(s_coord, me[1 - axis], axis)
        elif attempt == 0 and wp.abs(me[1 - axis] - lane) >= 310.0:
            # Mecanum diagonal shortcut straight to flank entry point vb!
            va = vb
        else:
            va = _axis_vec(me[axis], skirt, axis)
        if (not _seg_blocked_car(me, va, opp, 318.0)
                and not _seg_blocked_car(va, vb, opp, 318.0)
                and not _seg_blocked_car(vb, start, opp, 318.0)):
            r0 = va
            r1 = vb
            ok = 1
            break
    if ok == 0:
        return

    approach_len = wp.length(me - r0) + wp.length(r0 - r1) + wp.length(r1 - start)
    push_len = wp.length(start - end)
    eta = 0.48 + (approach_len + 1.15 * push_len) / 650.0
    if eta > rem + 0.08:
        return

    # Race-condition check for tempo_intercept / gold_spoil: must arrive ahead of opponent!
    if (s_id == 6 or s_id == 11) and opp_valid:
        t_me_arr = approach_len / 650.0
        t_opp_arr = wp.length(opp - wp.vec2(ax, ay)) / 650.0
        if t_me_arr + 0.30 > t_opp_arr + 0.55:
            return

    # Rollout whole-strip effects across all 32 believed pieces.
    own_delta = float(0.0)
    opp_delta = float(0.0)
    progress = float(0.0)
    exile_delay = float(0.0)
    protect_loss = float(0.0)
    push_cnt = float(0.0)
    flank_hit = float(0.0)
    gold_hits = float(0.0)
    stage_gain = float(0.0)
    spoil_gain = float(0.0)

    for j in range(32):
        if tracks[w, side, j, 4] < 0.0 or tracks[w, side, j, 5] < 0.14:
            continue
        p = wp.vec2(tracks[w, side, j, 0], tracks[w, side, j, 1])
        if _seg_point_dist(p, r0, r1) < 165.0 or _seg_point_dist(p, r1, start) < 165.0:
            flank_hit += 1.0
        lat = wp.abs(p[1 - axis] - lane)
        u = sign * p[axis]
        if lat > 180.0 or u < sign * s_coord + 145.0 or u > sign * e_coord + 183.5:
            continue
        cf = tracks[w, side, j, 5]
        edge_f = wp.clamp((183.0 - lat) / 36.0, 0.2, 1.0) * cf
        ow = tracks[w, side, j, 7] * edge_f
        ew = tracks[w, side, j, 8] * edge_f
        packed = wp.clamp((u - rear) * 0.20, 0.0, 115.0)
        to = wp.clamp(e_coord + sign * (183.5 + packed), 33.5, length - 33.5)
        pp = _axis_vec(to, p[1 - axis], axis)
        push_cnt += edge_f
        was_own_in = _in_goal_mm(p, side)
        now_own_in = _in_goal_mm(pp, side)
        was_opp_in = _in_goal_mm(p, 1 - side)
        now_opp_in = _in_goal_mm(pp, 1 - side)
        own_delta += ow * (float(now_own_in) - float(was_own_in))
        opp_delta += ew * (float(now_opp_in) - float(was_opp_in))
        if was_own_in and not now_own_in:
            protect_loss += ow
        if now_own_in and not was_own_in and ow > 0.30:
            gold_hits += edge_f
        progress += ow * (_dist_goal_mm(p, side) - _dist_goal_mm(pp, side)) / 1050.0
        # Exile delay: burying enemy value flush near north/south long wall (y<90 or y>1910) costs 6-10s!
        d_wall_before = wp.min(p[1], 2000.0 - p[1])
        d_wall_after = wp.min(pp[1], 2000.0 - pp[1])
        if d_wall_before > 110.0 and d_wall_after < 95.0:
            exile_delay += 0.9 * (ew - 1.15 * ow)
        elif was_opp_in and not now_opp_in:
            exile_delay += 0.35 * ew * (wp.length(pp - p) / 450.0)
        # Staging gain: own value brought cleanly into protected staging buffer outside own goal.
        dist_h_after = _dist_goal_mm(pp, side)
        if not now_own_in and dist_h_after < 460.0 and _dist_goal_mm(p, side) > dist_h_after + 100.0:
            stage_gain += ow
        # Intercept/spoil gain: enemy value knocked out of enemy goal Y-corridor.
        if p[1] > 733.5 and p[1] < 1266.5 and (pp[1] < 700.0 or pp[1] > 1300.0):
            spoil_gain += ew - 0.55 * ow

    if push_cnt < 0.18:
        return

    voi = _voi_along_segment(me, end, side, summary, w)
    net_delta = own_delta - opp_delta
    risk = wp.where(opp_valid, wp.clamp((480.0 - _seg_point_dist(opp, start, end)) / 240.0, 0.0, 1.0), 0.0)

    score = float(BAD_SCORE)
    if s_id == 0:
        if own_delta < 0.25 and progress < 0.4:
            return
        score = 1.45 * net_delta + 0.40 * progress - 0.90 * protect_loss + 0.15 * voi - 0.16 * flank_hit - 0.45 * risk
    elif s_id == 1:
        if own_delta < 0.35:
            return
        score = 1.55 * net_delta - 0.90 * protect_loss + 0.12 * voi - 0.14 * flank_hit - 0.40 * risk
    elif s_id == 3:
        if opp_delta >= -0.20:
            return
        score = -1.65 * opp_delta + 0.95 * own_delta + 0.75 * exile_delay - 0.85 * protect_loss + 0.12 * voi - 0.35 * risk
    elif s_id == 4:
        if exile_delay < 2.2:
            return
        score = 0.65 * exile_delay + 0.80 * net_delta - 0.85 * protect_loss + 0.10 * voi - 0.40 * risk
    elif s_id == 5:
        if now < 82.0:
            if stage_gain < 1.2:
                return
            score = 0.62 * stage_gain + 0.25 * exile_delay - 0.85 * protect_loss + 0.15 * voi - 0.30 * risk
        else:
            if own_delta < 0.35:
                return
            unrec = wp.where(rem - eta < 14.0, 1.75, 1.25)
            score = unrec * 1.50 * net_delta - 0.95 * protect_loss - 0.30 * risk
    elif s_id == 6:
        if spoil_gain < 0.8 and exile_delay < 0.8:
            return
        score = 0.78 * spoil_gain + 0.45 * exile_delay + 0.65 * net_delta - 0.80 * protect_loss - 0.45 * risk
    elif s_id == 9:
        score = 0.25 * push_cnt + 0.45 * progress + 0.30 * exile_delay + 0.70 * net_delta - 0.80 * protect_loss - 0.25 * risk
    elif s_id == 10:
        if gold_hits < 0.25:
            return
        score = 18.0 * wp.min(1.0, gold_hits) - 0.18 * flank_hit - 0.50 * risk
        score = score / (0.20 + eta)
    elif s_id == 11:
        if spoil_gain < 0.30:
            return
        score = 3.0 * wp.min(1.0, spoil_gain) - 0.40 * risk
        score = score / (0.35 + eta)

    if not is_gold_mode:
        score = score / (0.60 + 0.42 * eta)

    cand_score[w, side, idx] = score
    cand_route[w, side, idx, 0] = r0[0]
    cand_route[w, side, idx, 1] = r0[1]
    cand_route[w, side, idx, 2] = r1[0]
    cand_route[w, side, idx, 3] = r1[1]
    cand_route[w, side, idx, 4] = start[0]
    cand_route[w, side, idx, 5] = start[1]
    cand_route[w, side, idx, 6] = end[0]
    cand_route[w, side, idx, 7] = end[1]
    cand_route[w, side, idx, 8] = end[0]
    cand_route[w, side, idx, 9] = end[1]
    cand_route[w, side, idx, 10] = end[0]
    cand_route[w, side, idx, 11] = end[1]
    cand_pphase[w, side, idx] = 3
    cand_aff[w, side, idx, 0] = 1.0
    cand_aff[w, side, idx, 1] = net_delta
    cand_aff[w, side, idx, 2] = wp.max(0.0, exile_delay)
    cand_aff[w, side, idx, 3] = wp.min(4.0, voi)
    cand_aff[w, side, idx, 4] = eta
    cand_aff[w, side, idx, 5] = risk


@wp.kernel(enable_backward=False)
def _reduce_skills(
    active: wp.array(dtype=int),
    cand_score: wp.array3d(dtype=float),
    cand_route: wp.array4d(dtype=float),
    cand_aff: wp.array4d(dtype=float),
    cand_pphase: wp.array3d(dtype=int),
    best_score: wp.array3d(dtype=float),
    best_route: wp.array4d(dtype=float),
    best_aff: wp.array4d(dtype=float),
    best_pphase: wp.array3d(dtype=int),
):
    w, side, s_id = wp.tid()
    if active[w] == 0:
        best_score[w, side, s_id] = BAD_SCORE
        best_aff[w, side, s_id, 0] = 0.0
        return
    base = s_id * LOCAL_CANDS
    best = float(BAD_SCORE)
    best_idx = int(-1)
    for lc in range(LOCAL_CANDS):
        sc = cand_score[w, side, base + lc]
        if sc > best:
            best = sc
            best_idx = base + lc
    best_score[w, side, s_id] = best
    if best_idx >= 0:
        best_pphase[w, side, s_id] = cand_pphase[w, side, best_idx]
        for k in range(2 * WAYPOINTS):
            best_route[w, side, s_id, k] = cand_route[w, side, best_idx, k]
        for f in range(AFF_DIM):
            best_aff[w, side, s_id, f] = cand_aff[w, side, best_idx, f]
    else:
        best_pphase[w, side, s_id] = 5
        for f in range(AFF_DIM):
            best_aff[w, side, s_id, f] = 0.0


@wp.kernel(enable_backward=False)
def _commit_and_follow_v2(
    cars_v2: wp.array3d(dtype=float),
    opp_kin: wp.array3d(dtype=float),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    side_mask: wp.array2d(dtype=int),
    chosen_skill: wp.array2d(dtype=int),
    do_switch: wp.array2d(dtype=int),
    best_route: wp.array4d(dtype=float),
    best_aff: wp.array4d(dtype=float),
    best_pphase: wp.array3d(dtype=int),
    exec_skill: wp.array2d(dtype=int),
    exec_route: wp.array4d(dtype=float),
    exec_phase: wp.array2d(dtype=int),
    exec_pphase: wp.array2d(dtype=int),
    exec_meta: wp.array3d(dtype=float),
    exec_stall: wp.array3d(dtype=float),
    switch_counts: wp.array2d(dtype=int),
    skill_usage: wp.array3d(dtype=int),
    cmd: wp.array2d(dtype=float),
):
    w, side = wp.tid()
    if active[w] == 0 or side_mask[w, side] == 0:
        return
    now = float(ticks[w]) * 0.005
    me = wp.vec2(cars_v2[w, side, 0], cars_v2[w, side, 1])
    opp_valid = opp_kin[w, side, 0] >= 0.0 and opp_kin[w, side, 4] < 1.5
    opp = wp.where(opp_valid, wp.vec2(opp_kin[w, side, 0], opp_kin[w, side, 1]), wp.vec2(-1000.0, -1000.0))

    cur = exec_skill[w, side]
    stalled = bool(False)
    if cur >= 0 and now - exec_stall[w, side, 0] > 1.35:
        if wp.length(me - wp.vec2(exec_stall[w, side, 1], exec_stall[w, side, 2])) < 35.0:
            stalled = True
        exec_stall[w, side, 0] = now
        exec_stall[w, side, 1] = me[0]
        exec_stall[w, side, 2] = me[1]

    done_route = (cur < 0) or (exec_phase[w, side] >= WAYPOINTS) or (now >= exec_meta[w, side, 1]) or stalled
    req_skill = chosen_skill[w, side]
    want_commit = done_route or (do_switch[w, side] != 0)

    if want_commit and req_skill >= 0 and req_skill < N_SKILLS and best_aff[w, side, req_skill, 0] > 0.5:
        if cur >= 0 and cur != req_skill:
            switch_counts[w, side] += 1
        exec_skill[w, side] = req_skill
        skill_usage[w, side, req_skill] += 1
        exec_phase[w, side] = 0
        exec_pphase[w, side] = best_pphase[w, side, req_skill]
        tot = float(0.0)
        prev_pt = me
        for k in range(WAYPOINTS):
            px = best_route[w, side, req_skill, 2 * k]
            py = best_route[w, side, req_skill, 2 * k + 1]
            exec_route[w, side, k, 0] = px
            exec_route[w, side, k, 1] = py
            tot += wp.length(wp.vec2(px, py) - prev_pt)
            prev_pt = wp.vec2(px, py)
        eta = best_aff[w, side, req_skill, 4]
        exec_meta[w, side, 0] = now
        exec_meta[w, side, 1] = now + wp.max(1.2, 1.45 * eta + 1.1)
        exec_meta[w, side, 2] = wp.max(1.0, tot)
        exec_meta[w, side, 3] = tot
        exec_meta[w, side, 4] = 0.0
        exec_meta[w, side, 5] = 0.0
        exec_stall[w, side, 0] = now
        exec_stall[w, side, 1] = me[0]
        exec_stall[w, side, 2] = me[1]
    elif done_route and (req_skill < 0 or best_aff[w, side, req_skill, 0] <= 0.5):
        # Fallback: gently cruise toward midfield to acquire visual observations.
        exec_skill[w, side] = -1
        exec_phase[w, side] = WAYPOINTS
        exec_meta[w, side, 4] = 1.0
        exec_meta[w, side, 5] = 0.0
        mid_t = wp.vec2(1500.0, wp.where(side == 0, 880.0, 1120.0))
        d_m = mid_t - me
        ln = wp.length(d_m)
        if ln > 80.0:
            u = d_m / ln
            cmd[w, 2 * side] = u[0] * 0.45
            cmd[w, 2 * side + 1] = u[1] * 0.45
        else:
            cmd[w, 2 * side] = 0.0
            cmd[w, 2 * side + 1] = 0.0
        return

    # Advance waypoints.
    k = exec_phase[w, side]
    for _ in range(WAYPOINTS):
        if k < WAYPOINTS:
            pt = wp.vec2(exec_route[w, side, k, 0], exec_route[w, side, k, 1])
            if wp.length(pt - me) < 34.0:
                k += 1
    exec_phase[w, side] = k
    if k >= WAYPOINTS:
        exec_meta[w, side, 4] = 1.0
        exec_meta[w, side, 5] = 0.0
        cmd[w, 2 * side] = 0.0
        cmd[w, 2 * side + 1] = 0.0
        return

    # Compute remaining path length & progress.
    rem_len = wp.length(wp.vec2(exec_route[w, side, k, 0], exec_route[w, side, k, 1]) - me)
    for j in range(k + 1, WAYPOINTS):
        p_a = wp.vec2(exec_route[w, side, j - 1, 0], exec_route[w, side, j - 1, 1])
        p_b = wp.vec2(exec_route[w, side, j, 0], exec_route[w, side, j, 1])
        rem_len += wp.length(p_b - p_a)
    tot_len = wp.max(1.0, exec_meta[w, side, 2])
    exec_meta[w, side, 3] = rem_len
    exec_meta[w, side, 4] = wp.clamp(1.0 - rem_len / tot_len, 0.0, 1.0)
    exec_meta[w, side, 5] = wp.where(k >= exec_pphase[w, side] and exec_pphase[w, side] < 5, 1.0, 0.0)

    target = wp.vec2(exec_route[w, side, k, 0], exec_route[w, side, k, 1])
    delta = target - me
    dist = wp.length(delta)
    unit = delta / wp.max(dist, 0.1)
    speed = wp.min(650.0, wp.min(dist / 0.15, wp.sqrt(3600.0 * wp.max(1.0, dist - 10.0))))
    ahead = me + unit * wp.min(dist, speed * 0.28)

    # Proactive legal anti-collision / anti-ramming sidestep (328 mm envelope).
    if opp_valid and _seg_blocked_car(me, ahead, opp, 328.0) and wp.length(ahead - opp) < wp.length(me - opp):
        off = me - opp
        avoid_axis = int(0)
        if wp.abs(off[0]) > wp.abs(off[1]):
            avoid_axis = 1
        s_dir = wp.where(off[avoid_axis] >= 0.0, 1.0, -1.0)
        if wp.abs(off[avoid_axis]) < 10.0:
            s_dir = wp.where(side == 0, 1.0, -1.0)
        span = wp.where(avoid_axis == 0, 3000.0, 2000.0)
        s_pos = wp.clamp(me[avoid_axis] + s_dir * 270.0, 150.0, span - 150.0)
        if wp.abs(s_pos - me[avoid_axis]) < 50.0:
            avoid_axis = 1 - avoid_axis
            span = wp.where(avoid_axis == 0, 3000.0, 2000.0)
            s_pos = wp.clamp(me[avoid_axis] + wp.where(off[avoid_axis] >= 0.0, 1.0, -1.0) * 240.0, 150.0, span - 150.0)
        dest = _axis_vec(s_pos, me[1 - avoid_axis], avoid_axis)
        d_ev = dest - me
        unit = d_ev / wp.max(wp.length(d_ev), 1.0)
        speed = wp.min(380.0, wp.length(d_ev) / 0.15)
        # Force replan shortly after evading so we don't keep driving into the rival.
        exec_meta[w, side, 1] = wp.min(exec_meta[w, side, 1], now + 0.45)

    cmd[w, 2 * side] = unit[0] * speed * 0.001
    cmd[w, 2 * side + 1] = unit[1] * speed * 0.001


class SkillLibraryGPU:
    """Batched CUDA evaluator + route executor for all 12 Strategy V2 skills."""

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.n = int(nworld)
        self.cand_score = wp.empty((self.n, 2, N_SKILLS * LOCAL_CANDS), dtype=float, device=self.dev)
        self.cand_route = wp.empty((self.n, 2, N_SKILLS * LOCAL_CANDS, 2 * WAYPOINTS), dtype=float, device=self.dev)
        self.cand_aff = wp.empty((self.n, 2, N_SKILLS * LOCAL_CANDS, AFF_DIM), dtype=float, device=self.dev)
        self.cand_pphase = wp.empty((self.n, 2, N_SKILLS * LOCAL_CANDS), dtype=int, device=self.dev)

        self.best_score = wp.empty((self.n, 2, N_SKILLS), dtype=float, device=self.dev)
        self.best_route = wp.empty((self.n, 2, N_SKILLS, 2 * WAYPOINTS), dtype=float, device=self.dev)
        self.best_aff = wp.empty((self.n, 2, N_SKILLS, AFF_DIM), dtype=float, device=self.dev)
        self.best_pphase = wp.empty((self.n, 2, N_SKILLS), dtype=int, device=self.dev)

        self.exec_skill = wp.full((self.n, 2), -1, dtype=int, device=self.dev)
        self.exec_route = wp.zeros((self.n, 2, WAYPOINTS, 2), dtype=float, device=self.dev)
        self.exec_phase = wp.full((self.n, 2), WAYPOINTS, dtype=int, device=self.dev)
        self.exec_pphase = wp.full((self.n, 2), 5, dtype=int, device=self.dev)
        self.exec_meta = wp.zeros((self.n, 2, 6), dtype=float, device=self.dev)
        self.exec_stall = wp.zeros((self.n, 2, 3), dtype=float, device=self.dev)
        self.switch_counts = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self.skill_usage = wp.zeros((self.n, 2, N_SKILLS), dtype=int, device=self.dev)
        self.reset()

    def reset(self):
        self.exec_skill.fill_(-1)
        self.exec_route.zero_()
        self.exec_phase.fill_(WAYPOINTS)
        self.exec_pphase.fill_(5)
        self.exec_meta.zero_()
        self.exec_stall.zero_()
        self.switch_counts.zero_()
        self.skill_usage.zero_()

    def evaluate(self, cars_v2, tracks, summary, opp_kin, ticks, active, golden: bool = False):
        wp.launch(
            _eval_skill_candidates,
            (self.n, 2, N_SKILLS * LOCAL_CANDS),
            [
                cars_v2, tracks, summary, opp_kin, ticks, active, int(golden),
                self.cand_score, self.cand_route, self.cand_aff, self.cand_pphase,
            ],
            device=self.dev,
        )
        wp.launch(
            _reduce_skills,
            (self.n, 2, N_SKILLS),
            [
                active, self.cand_score, self.cand_route, self.cand_aff, self.cand_pphase,
                self.best_score, self.best_route, self.best_aff, self.best_pphase,
            ],
            device=self.dev,
        )
        return self.best_score, self.best_aff

    def execute(self, cars_v2, opp_kin, ticks, active, side_mask, chosen_skill, do_switch, cmd):
        wp.launch(
            _commit_and_follow_v2,
            (self.n, 2),
            [
                cars_v2, opp_kin, ticks, active, side_mask, chosen_skill, do_switch,
                self.best_route, self.best_aff, self.best_pphase,
                self.exec_skill, self.exec_route, self.exec_phase, self.exec_pphase,
                self.exec_meta, self.exec_stall, self.switch_counts, self.skill_usage, cmd,
            ],
            device=self.dev,
        )
        return cmd
