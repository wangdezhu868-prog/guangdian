"""12-skill 4-face locked-heading mecanum tactical library (NumPy).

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
import math
import numpy as np

from .belief import _in_goal_cpu


SKILL_NAMES = (
    "return_x",
    "wall_slide_return",
    "l_combo_score",
    "exile_clear",
    "king_exile",
    "stage_buzzer_beater",
    "tempo_intercept",
    "shadow_guard",
    "active_recon_raid",
    "scatter_split",
    "gold_blitz",
    "gold_spoil",
)
N_SKILLS = len(SKILL_NAMES)
SKILL_ID = {n: i for i, n in enumerate(SKILL_NAMES)}
LOCAL_CANDS = 64
WAYPOINTS = 6
AFF_DIM = 6  # [feasible, net_margin_delta, exile_delay_s, voi_gain, eta_s, legal_risk]
BAD_SCORE = -1.0e7


# ---------------- Portable zero-CUDA NumPy parity implementation ----------------

def _dist_goal_cpu(px: float, py: float, team: int) -> float:
    left = float(team) * 2600.0
    dx = max(0.0, max(left + 40.0 - px, px - left - 360.0))
    dy = max(0.0, max(740.0 - py, py - 1260.0))
    return math.hypot(dx, dy)


def _seg_blocked_cpu(ax: float, ay: float, bx: float, by: float, ex: float, ey: float, pad: float) -> bool:
    if ex < 0.0:
        return False
    if (ax < bx and (ex + pad < ax or ex - pad > bx)) or (ax >= bx and (ex + pad < bx or ex - pad > ax)):
        return False
    if (ay < by and (ey + pad < ay or ey - pad > by)) or (ay >= by and (ey + pad < by or ey - pad > ay)):
        return False
    ox, oy = ax - ex, ay - ey
    sx, sy = bx - ax, by - ay
    if abs(ox) < pad and abs(oy) < pad and (sx * ox + sy * oy) >= 0.0 and math.hypot(bx - ex, by - ey) > math.hypot(ox, oy) + 1.0:
        return False
    near, far = 0.0, 1.0
    if abs(sx) < 0.001:
        if abs(ox) >= pad:
            return False
    else:
        lo = (-pad - ox) / sx
        hi = (pad - ox) / sx
        if lo < hi:
            if lo > near: near = lo
            if hi < far: far = hi
        else:
            if hi > near: near = hi
            if lo < far: far = lo
    if abs(sy) < 0.001:
        if abs(oy) >= pad:
            return False
    else:
        lo = (-pad - oy) / sy
        hi = (pad - oy) / sy
        if lo < hi:
            if lo > near: near = lo
            if hi < far: far = hi
        else:
            if hi > near: near = hi
            if lo < far: far = lo
    return near <= far


def _seg_pt_dist_cpu(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    t = min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / max(1.0, dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def _voi_seg_cpu(ax: float, ay: float, bx: float, by: float, side: int, summary: np.ndarray) -> float:
    away_x = 2800.0 - float(side) * 2600.0
    home_x = 200.0 + float(side) * 2600.0
    gain = 0.0
    if _seg_pt_dist_cpu(away_x, 1000.0, ax, ay, bx, by) < 1150.0:
        gain += float(summary[10])
    if _seg_pt_dist_cpu(home_x, 1000.0, ax, ay, bx, by) < 1150.0:
        gain += float(summary[11])
    if _seg_pt_dist_cpu(1500.0, 1000.0, ax, ay, bx, by) < 1050.0:
        gain += 0.6 * float(summary[12])
    if _seg_pt_dist_cpu(1500.0, 420.0, ax, ay, bx, by) < 1000.0:
        gain += 0.5 * float(summary[13])
    if _seg_pt_dist_cpu(1500.0, 1580.0, ax, ay, bx, by) < 1000.0:
        gain += 0.5 * float(summary[14])
    return gain


class SkillLibraryCPU:
    """Fast portable zero-CUDA NumPy mirror of SkillLibraryGPU (< 1.5 ms per tick)."""

    def __init__(self, team: int):
        self.side = int(team)
        self.best_score = np.full(N_SKILLS, BAD_SCORE, dtype=np.float32)
        self.best_route = np.zeros((N_SKILLS, WAYPOINTS, 2), dtype=np.float32)
        self.best_aff = np.zeros((N_SKILLS, AFF_DIM), dtype=np.float32)
        self.best_pphase = np.full(N_SKILLS, 5, dtype=np.int32)
        self.exec_skill = -1
        self.exec_route = np.zeros((WAYPOINTS, 2), dtype=np.float32)
        self.exec_phase = WAYPOINTS
        self.exec_pphase = 5
        self.exec_meta = np.zeros(6, dtype=np.float32)
        self.exec_stall = np.zeros(3, dtype=np.float32)
        self.switch_counts = 0
        self.skill_usage = np.zeros(N_SKILLS, dtype=np.int32)

    def reset(self):
        self.exec_skill = -1
        self.exec_route.fill(0.0)
        self.exec_phase = WAYPOINTS
        self.exec_pphase = 5
        self.exec_meta.fill(0.0)
        self.exec_stall.fill(0.0)
        self.switch_counts = 0
        self.skill_usage.fill(0)

    def evaluate(self, car_v2: np.ndarray, tracks: np.ndarray, summary: np.ndarray,
                 opp_kin: np.ndarray, now: float, golden: bool = False):
        self.best_score.fill(BAD_SCORE)
        self.best_aff.fill(0.0)
        self.best_pphase.fill(5)

        side = self.side
        rem = (60.0 if golden else 120.0) - now
        if rem <= 0.15:
            return self.best_score, self.best_aff

        mx, my = float(car_v2[0]), float(car_v2[1])
        opp_valid = float(opp_kin[0]) >= 0.0 and float(opp_kin[4]) < 1.8
        ox = float(opp_kin[0]) if opp_valid else -1000.0
        oy = float(opp_kin[1]) if opp_valid else -1000.0
        ovx = float(opp_kin[2]) if opp_valid else 0.0
        ovy = float(opp_kin[3]) if opp_valid else 0.0
        opx = min(2850.0, max(150.0, ox + 1.5 * ovx))
        opy = min(1850.0, max(150.0, oy + 1.5 * ovy))

        home_x = 200.0 + 2600.0 * float(side)
        away_x = 3000.0 - home_x
        home_dir = -1.0 if side == 0 else 1.0

        # Pre-filter active belief pieces into compact NumPy arrays for < 1 ms CPU evaluation.
        act_mask = (tracks[:, 4] >= 0.0) & (tracks[:, 5] >= 0.14)
        act_tr = tracks[act_mask]
        n_act = int(act_tr.shape[0])
        if n_act > 0:
            px_a = act_tr[:, 0]
            py_a = act_tr[:, 1]
            cf_a = act_tr[:, 5]
            ow_a = act_tr[:, 7]
            ew_a = act_tr[:, 8]
            home_left = float(side) * 2600.0
            opp_left = float(1 - side) * 2600.0
            in_y_goal = (py_a > 733.5) & (py_a < 1266.5)
            was_own_a = in_y_goal & (px_a > home_left + 33.5) & (px_a < home_left + 366.5)
            was_opp_a = in_y_goal & (px_a > opp_left + 33.5) & (px_a < opp_left + 366.5)
            dx_h = np.maximum(np.float32(0.0), np.maximum(np.float32(home_left + 40.0) - px_a, px_a - np.float32(home_left + 360.0)))
            dy_g = np.maximum(np.float32(0.0), np.maximum(np.float32(740.0) - py_a, py_a - np.float32(1260.0)))
            dist_home_a = np.hypot(dx_h, dy_g)
            d_wall_before_a = np.minimum(py_a, np.float32(2000.0) - py_a)
            pts = list(zip(range(n_act), px_a.tolist(), py_a.tolist(), cf_a.tolist(), ow_a.tolist(), ew_a.tolist()))
        else:
            pts = []

        def consider(s_id, sc, route6, aff6, pphase):
            if sc > self.best_score[s_id]:
                self.best_score[s_id] = sc
                self.best_route[s_id] = route6
                self.best_aff[s_id] = aff6
                self.best_pphase[s_id] = pphase

        # Skill 7: shadow_guard (only when actually defending a late-game lead!)
        if not golden and now >= 78.0 and opp_valid and float(summary[0]) >= 1.5 and float(summary[2]) >= 0.8:
            d_opp_h = math.hypot(ox - home_x, oy - 1000.0)
            if d_opp_h <= 1450.0:
                gx = 540.0 if side == 0 else 2460.0
                own_g, margin = float(summary[0]), float(summary[2])
                for lc in range(4):
                    if lc == 0:
                        ty = min(1440.0, max(560.0, oy + 0.65 * ovy))
                    elif lc == 1:
                        ty = 760.0
                    elif lc == 2:
                        ty = 1240.0
                    else:
                        ty = 1000.0
                    tx = gx
                    if math.hypot(tx - ox, ty - oy) < 380.0:
                        ty = min(1700.0, max(300.0, oy + (400.0 if ty >= oy else -400.0)))
                    r0x, r0y = tx, my
                    if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 325.0) or _seg_blocked_cpu(r0x, r0y, tx, ty, ox, oy, 325.0):
                        r0x, r0y = mx, ty
                        if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 325.0) or _seg_blocked_cpu(r0x, r0y, tx, ty, ox, oy, 325.0):
                            continue
                    eta = 1.20 + (math.hypot(mx - r0x, my - r0y) + math.hypot(r0x - tx, r0y - ty)) / 650.0
                    if eta > rem:
                        continue
                    threat = min(1.4, max(0.1, (1450.0 - d_opp_h) / 950.0))
                    late_boost = 1.4 if now > 96.0 else 0.85
                    sc = (late_boost * (0.40 * min(10.0, own_g) * threat)) / (0.85 + 0.35 * eta)
                    r6 = np.array([[r0x, r0y]] + [[tx, ty]] * 5, dtype=np.float32)
                    aff = np.array([1.0, 0.35 * own_g * threat, 2.5 * threat,
                                    _voi_seg_cpu(mx, my, tx, ty, side, summary), eta,
                                    0.35 if math.hypot(tx - ox, ty - oy) < 420.0 else 0.05], dtype=np.float32)
                    consider(7, sc, r6, aff, 5)

        # Skill 8: active_recon_raid (VOI-guided camera skim calibrated to pts/s scale)
        p_threat = float(summary[9])
        vantages = (
            (2550.0 if side == 0 else 450.0, 560.0, 1.35 * float(summary[10]) + 0.35 * p_threat, True),
            (2550.0 if side == 0 else 450.0, 1440.0, 1.35 * float(summary[10]) + 0.35 * p_threat, True),
            (750.0 if side == 0 else 2250.0, 1000.0, 1.10 * float(summary[11]), False),
            (1500.0, 1000.0, float(summary[12]), False),
            (1500.0, 520.0, 0.85 * float(summary[13]), False),
            (1500.0, 1480.0, 0.85 * float(summary[14]), False),
            (away_x, 540.0, 1.25 * float(summary[10]) + 0.45 * p_threat, True),
            (away_x, 1460.0, 1.25 * float(summary[10]) + 0.45 * p_threat, True),
        )
        blind_boost = 3.0 if float(summary[4]) < 3.0 else (1.2 if float(summary[3]) < 2.0 else 0.0)
        for tx, ty, vv, is_ep in vantages:
            if math.hypot(mx - tx, my - ty) < 220.0:
                continue
            r0x, r0y = tx, my
            if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 320.0) or _seg_blocked_cpu(r0x, r0y, tx, ty, ox, oy, 320.0):
                r0x, r0y = mx, ty
                if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 320.0) or _seg_blocked_cpu(r0x, r0y, tx, ty, ox, oy, 320.0):
                    continue
            eta = 0.55 + (math.hypot(mx - r0x, my - r0y) + math.hypot(r0x - tx, r0y - ty)) / 650.0
            if eta > rem:
                continue
            svoi = vv + 0.20 * _voi_seg_cpu(mx, my, tx, ty, side, summary)
            t_boost = (0.90 * p_threat) if (is_ep and p_threat >= 1.5) else 0.0
            sc = (0.55 * svoi + blind_boost + t_boost) / (0.75 + 0.45 * eta)
            r6 = np.array([[r0x, r0y]] + [[tx, ty]] * 5, dtype=np.float32)
            aff = np.array([1.0, 0.4 * p_threat, 0.0, min(4.0, svoi), eta, 0.05], dtype=np.float32)
            consider(8, sc, r6, aff, 5)

        # Skill 2: l_combo_score (variant 0: zero-turn 2-phase L-combo; variant 1: fast 1-step corridor align)
        seen_lcombo = set()
        for _, ax, ay, _, a_ow, _ in pts:
            if a_ow < 0.5 or (760.0 < ay < 1240.0):
                continue
            if (side == 0 and ax < 380.0) or (side == 1 and ax > 2620.0):
                continue
            sign_y = 1.0 if ay < 1000.0 else -1.0
            target_y = 1000.0 - sign_y * 50.0
            lane_x = min(2580.0, max(420.0, round(ax / 65.0) * 65.0))
            rear_y = 1.0e6
            lo_y = sign_y * ay - 160.0
            hi_y = sign_y * target_y - 20.0
            for _, px_i, py_i, _, _, _ in pts:
                raw_s1 = py_i - sign_y * 215.0
                if raw_s1 < 150.0 or raw_s1 > 1850.0:
                    continue
                if abs(px_i - lane_x) <= 155.0:
                    sy_p = sign_y * py_i
                    if lo_y <= sy_p < hi_y and sy_p < rear_y:
                        rear_y = sy_p
            if rear_y > 1.0e5:
                continue
            lkey = (lane_x, sign_y, target_y, round(rear_y, 1))
            if lkey in seen_lcombo:
                continue
            seen_lcombo.add(lkey)
            s1_y = sign_y * (rear_y - 215.0)
            if s1_y < 150.0 or s1_y > 1850.0:
                continue
            e1_y = min(1850.0, max(150.0, target_y - sign_y * 183.5))
            if sign_y * (e1_y - s1_y) < 50.0:
                continue
            if _seg_blocked_cpu(lane_x, s1_y, lane_x, e1_y, ox, oy, 315.0):
                continue
            r0x, r0y = lane_x, my
            if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 315.0) or _seg_blocked_cpu(r0x, r0y, lane_x, s1_y, ox, oy, 315.0):
                r0x, r0y = mx, s1_y
                if _seg_blocked_cpu(mx, my, r0x, r0y, ox, oy, 315.0) or _seg_blocked_cpu(r0x, r0y, lane_x, s1_y, ox, oy, 315.0):
                    continue

            # Variant 1: Fast 1-step corridor align (vertical push into [733.5, 1266.5] ready for return_x!)
            plen1 = math.hypot(mx - r0x, my - r0y) + math.hypot(r0x - lane_x, r0y - s1_y) + 1.15 * abs(e1_y - s1_y)
            eta1 = 0.45 + plen1 / 650.0
            if eta1 <= rem:
                aligned_own = aligned_opp = 0.0
                for _, px_i, py_i, cf_i, ow_i, ew_i in pts:
                    if (abs(px_i - lane_x) <= 155.0
                            and (sign_y * s1_y + 145.0) <= sign_y * py_i <= (sign_y * e1_y + 185.0)
                            and (py_i < 733.5 or py_i > 1266.5)):
                        aligned_own += ow_i * cf_i
                        aligned_opp += ew_i * cf_i
                if aligned_own >= 0.8:
                    voi1 = _voi_seg_cpu(mx, my, lane_x, e1_y, side, summary)
                    net_al = aligned_own - 0.35 * aligned_opp
                    sc1 = (2.2 * min(1.0, aligned_own)) / (0.55 + eta1) if golden else (0.45 * net_al + 0.12 * voi1) / (0.85 + 0.55 * eta1)
                    r6_1 = np.array([[r0x, r0y], [lane_x, s1_y], [lane_x, e1_y], [lane_x, e1_y], [lane_x, e1_y], [lane_x, e1_y]], dtype=np.float32)
                    risk1 = 0.4 if (opp_valid and _seg_pt_dist_cpu(ox, oy, lane_x, s1_y, lane_x, e1_y) < 420.0) else 0.05
                    consider(2, sc1, r6_1, np.array([1.0, 0.5 * net_al, 0.0, voi1, eta1, risk1], dtype=np.float32), 2)

            # Variant 0: Full tight zero-turn 2-phase L-combo straight into own goal!
            x_behind = min(2850.0, max(150.0, lane_x - home_dir * 215.0))
            if abs(x_behind - lane_x) < 185.0:
                continue
            e2_x = min(2850.0, max(150.0, home_x - home_dir * 183.5))
            if (_seg_blocked_cpu(lane_x, e1_y, x_behind, e1_y, ox, oy, 315.0)
                    or _seg_blocked_cpu(x_behind, e1_y, x_behind, target_y, ox, oy, 315.0)
                    or _seg_blocked_cpu(x_behind, target_y, e2_x, target_y, ox, oy, 315.0)):
                continue
            plen = (math.hypot(mx - r0x, my - r0y) + math.hypot(r0x - lane_x, r0y - s1_y)
                    + 1.15 * abs(e1_y - s1_y) + abs(x_behind - lane_x) + abs(target_y - e1_y)
                    + 1.15 * abs(e2_x - x_behind))
            eta = 0.65 + plen / 650.0
            if eta > rem:
                continue
            own_del = opp_del = gold_p = 0.0
            for _, px_i, py_i, cf_i, ow_i, ew_i in pts:
                in_p1 = abs(px_i - lane_x) <= 155.0 and (sign_y * s1_y + 145.0) <= sign_y * py_i <= (sign_y * e1_y + 185.0)
                in_p2 = abs(py_i - target_y) <= 155.0 and (home_dir * x_behind + 145.0) <= home_dir * px_i <= (home_dir * e2_x + 185.0)
                if in_p1 or in_p2:
                    ow_h = ow_i * cf_i
                    ew_h = ew_i * cf_i
                    wo = (733.5 < py_i < 1266.5) and (home_left + 33.5 < px_i < home_left + 366.5)
                    we = (733.5 < py_i < 1266.5) and (opp_left + 33.5 < px_i < opp_left + 366.5)
                    if not wo:
                        own_del += ow_h
                        if ow_h > 0.35:
                            gold_p += cf_i
                    if we:
                        opp_del -= ew_h
            if own_del < 0.6:
                continue
            voi = _voi_seg_cpu(mx, my, e2_x, target_y, side, summary)
            net = own_del - opp_del
            sc = (12.0 * min(1.0, gold_p)) / (0.35 + eta) if golden else (1.35 * net + 0.20 * voi) / (0.65 + 0.40 * eta)
            r6 = np.array([[r0x, r0y], [lane_x, s1_y], [lane_x, e1_y], [x_behind, e1_y], [x_behind, target_y], [e2_x, target_y]], dtype=np.float32)
            risk = 0.4 if (opp_valid and _seg_pt_dist_cpu(ox, oy, x_behind, target_y, e2_x, target_y) < 420.0) else 0.05
            consider(2, sc, r6, np.array([1.0, net, 0.0, voi, eta, risk], dtype=np.float32), 2)

        # Single-strip skills (0, 1, 3, 4, 5, 6, 9, 10, 11): collect unique strips & evaluate in ONE (M, N_act) NumPy batch!
        strip_skills = (0, 1, 3, 4, 5, 6, 9, 10, 11) if golden else (0, 1, 3, 4, 5, 6, 9)
        batch_meta = []  # tuples of (s_id, axis, lane, sign, rear, s_coord, e_coord, r0x, r0y, r1x, r1y, stx, sty, enx, eny, eta, risk, length)
        was_own_list = was_own_a.tolist() if n_act > 0 else []
        was_opp_list = was_opp_a.tolist() if n_act > 0 else []
        pts_xy = [(p[1], p[2]) for p in pts]
        for s_id in strip_skills:
            if (s_id == 6 or s_id == 11) and not opp_valid:
                continue
            seen_strips = set()
            for p_idx, ax, ay, _, a_ow, a_ew in pts:
                # Per-piece fast pre-filter OUTSIDE variant loop
                if s_id == 0:
                    if ay < 660.0 or ay > 1340.0 or was_own_list[p_idx]:
                        continue
                elif s_id == 1:
                    if not ((42.0 < ax < 358.0) if side == 0 else (2642.0 < ax < 2958.0)) or (733.5 < ay < 1266.5):
                        continue
                elif s_id == 3:
                    if not was_opp_list[p_idx]:
                        continue
                elif s_id == 4:
                    if a_ew < 2.8 or min(ay, 2000.0 - ay) < 115.0:
                        continue
                elif s_id == 5:
                    if now < 82.0 and (was_own_list[p_idx] or a_ow < 0.7):
                        continue
                elif s_id == 6:
                    if a_ew < 0.8 and a_ow < 0.8:
                        continue
                    if _seg_pt_dist_cpu(ax, ay, ox, oy, opx, opy) > 360.0 and math.hypot(ax - opx, ay - opy) > 380.0:
                        continue
                elif s_id == 9:
                    if abs(ax - 1500.0) > 480.0 or abs(ay - 1000.0) > 420.0:
                        continue
                elif s_id == 10:
                    if a_ow < 0.35 or was_own_list[p_idx]:
                        continue
                else:  # s_id == 11
                    if a_ew < 0.35 or ay < 680.0 or ay > 1320.0:
                        continue
                    if math.hypot(ox - away_x, oy - 1000.0) > 1550.0 or math.hypot(ax - opx, ay - opy) > 480.0:
                        continue

                for variant in (0, 1):
                    if s_id == 0:
                        axis, lane, sign = 0, min(1230.0, max(770.0, round(ay / 55.0) * 55.0)), home_dir
                        dest = home_x if variant == 0 else home_x - home_dir * 45.0
                    elif s_id == 1:
                        axis, lane = 1, (185.0 if side == 0 else 2815.0)
                        sign = 1.0 if ay < 1000.0 else -1.0
                        dest = (1000.0 - sign * 50.0) if variant == 0 else (1000.0 + sign * 40.0)
                    elif s_id == 3:
                        axis, lane = 1, min(2815.0, max(185.0, round(ax / 60.0) * 60.0))
                        sign = -1.0 if variant == 0 else 1.0
                        deep_dest = 1955.0 if sign > 0.0 else 45.0
                        fast_dest = 1520.0 if sign > 0.0 else 480.0
                        dest = fast_dest if rem < 14.0 else deep_dest
                    elif s_id == 4:
                        axis, lane = 1, min(2790.0, max(210.0, round(ax / 65.0) * 65.0))
                        sign = -1.0 if variant == 0 else 1.0
                        dest = 1958.0 if sign > 0.0 else 42.0
                    elif s_id == 5:
                        if now < 82.0:
                            if variant == 0:
                                if ay < 680.0 or ay > 1320.0:
                                    continue
                                axis, lane, sign = 0, min(1220.0, max(780.0, round(ay / 60.0) * 60.0)), home_dir
                                dest = 560.0 if side == 0 else 2440.0
                                if (dest - ax) * sign < 90.0:
                                    continue
                            else:
                                if 740.0 < ay < 1260.0:
                                    continue
                                axis, lane, sign = 0, min(1780.0, max(220.0, round(ay / 75.0) * 75.0)), home_dir
                                dest = 210.0 if side == 0 else 2790.0
                                if (dest - ax) * sign < 90.0:
                                    continue
                        else:
                            in_x = (42.0 < ax < 358.0) if side == 0 else (2642.0 < ax < 2958.0)
                            if variant == 0 and 660.0 <= ay <= 1340.0 and not was_own_list[p_idx]:
                                axis, lane, sign, dest = 0, min(1230.0, max(770.0, round(ay / 55.0) * 55.0)), home_dir, home_x
                            elif variant == 1 and in_x and (ay <= 733.5 or ay >= 1266.5):
                                axis, lane = 1, (185.0 if side == 0 else 2815.0)
                                sign = 1.0 if ay < 1000.0 else -1.0
                                dest = 1000.0
                            else:
                                continue
                    elif s_id == 6:
                        axis, lane = 1, min(2760.0, max(240.0, round(ax / 70.0) * 70.0))
                        sign = -1.0 if variant == 0 else 1.0
                        dest = 1780.0 if sign > 0.0 else 220.0
                    elif s_id == 9:
                        axis, lane = 1, min(2050.0, max(950.0, round(ax / 75.0) * 75.0))
                        sign = -1.0 if variant == 0 else 1.0
                        dest = 1520.0 if sign > 0.0 else 480.0
                    elif s_id == 10:
                        in_x = (42.0 < ax < 358.0) if side == 0 else (2642.0 < ax < 2958.0)
                        if 675.0 <= ay <= 1325.0:
                            axis, lane, sign = 0, min(1230.0, max(770.0, ay)), home_dir
                            dest = 230.0 if side == 0 else 2770.0
                        elif variant == 1 and in_x and (ay < 733.5 or ay > 1266.5):
                            axis, lane = 1, (185.0 if side == 0 else 2815.0)
                            sign = 1.0 if ay < 1000.0 else -1.0
                            dest = 820.0 if sign > 0.0 else 1180.0
                        else:
                            continue
                    else:  # s_id == 11
                        axis, lane = 1, min(2750.0, max(250.0, ax))
                        sign = -1.0 if variant == 0 else 1.0
                        dest = 1480.0 if sign > 0.0 else 520.0

                    # Early dedup BEFORE rear scan for all skills that don't depend on anchor's longitudinal coord.
                    needs_anc = (s_id in (0, 10) and variant == 1) or (s_id in (6, 11))
                    if not needs_anc:
                        pre_k = (axis, lane, sign, dest)
                        if pre_k in seen_strips:
                            continue
                        seen_strips.add(pre_k)

                    length = 3000.0 if axis == 0 else 2000.0
                    max_e = length - 150.0
                    front_lim = sign * dest - 14.0
                    rear = 1.0e6
                    a_u = ax if axis == 0 else ay
                    min_u = sign * a_u - 10.0 if ((s_id == 0 or s_id == 10) and variant == 1) else -1.0e9
                    s_off = sign * 215.0
                    if axis == 0:
                        for px_i, py_i in pts_xy:
                            if abs(py_i - lane) <= 168.0:
                                raw_e = px_i - s_off
                                if 150.0 <= raw_e <= max_e:
                                    u_i = sign * px_i
                                    if min_u <= u_i < front_lim and u_i < rear:
                                        rear = u_i
                    else:
                        for px_i, py_i in pts_xy:
                            if abs(px_i - lane) <= 168.0:
                                raw_e = py_i - s_off
                                if 150.0 <= raw_e <= max_e:
                                    u_i = sign * py_i
                                    if min_u <= u_i < front_lim and u_i < rear:
                                        rear = u_i
                    if rear > 1.0e5:
                        continue
                    if needs_anc:
                        skey = (axis, lane, sign, dest, round(rear, 1))
                        if skey in seen_strips:
                            continue
                        seen_strips.add(skey)

                    s_coord = sign * (rear - 215.0)
                    if s_coord < 150.0 or s_coord > max_e:
                        continue
                    e_coord = min(max_e, max(150.0, dest - sign * 183.5))
                    if sign * (e_coord - s_coord) < 50.0:
                        continue
                    stx, sty = (s_coord, lane) if axis == 0 else (lane, s_coord)
                    enx, eny = (e_coord, lane) if axis == 0 else (lane, e_coord)
                    if _seg_blocked_cpu(stx, sty, enx, eny, ox, oy, 315.0):
                        continue

                    lane_size = 2000.0 if axis == 0 else 3000.0
                    me_u, me_v = (mx, my) if axis == 0 else (my, mx)
                    flank_dir = 1.0 if me_v >= lane else -1.0
                    ok = False
                    r0x = r0y = r1x = r1y = 0.0
                    for attempt in (0, 1):
                        skirt = min(lane_size - 150.0, max(150.0, lane + flank_dir * (1.0 if attempt == 0 else -1.0) * 355.0))
                        vbx, vby = (s_coord, skirt) if axis == 0 else (skirt, s_coord)
                        if sign * (me_u - s_coord) < 30.0:
                            vax, vay = mx, my
                            vbx, vby = (s_coord, me_v) if axis == 0 else (me_v, s_coord)
                        elif attempt == 0 and abs(me_v - lane) >= 310.0:
                            vax, vay = vbx, vby
                        else:
                            vax, vay = (me_u, skirt) if axis == 0 else (skirt, me_u)
                        if (not _seg_blocked_cpu(mx, my, vax, vay, ox, oy, 318.0)
                                and not _seg_blocked_cpu(vax, vay, vbx, vby, ox, oy, 318.0)
                                and not _seg_blocked_cpu(vbx, vby, stx, sty, ox, oy, 318.0)):
                            r0x, r0y, r1x, r1y, ok = vax, vay, vbx, vby, True
                            break
                    if not ok:
                        continue
                    app_len = math.hypot(mx - r0x, my - r0y) + math.hypot(r0x - r1x, r0y - r1y) + math.hypot(r1x - stx, r1y - sty)
                    push_len = math.hypot(stx - enx, sty - eny)
                    eta = 0.48 + (app_len + 1.15 * push_len) / 650.0
                    if eta > rem + 0.08:
                        continue
                    if (s_id == 6 or s_id == 11) and opp_valid:
                        if app_len / 650.0 + 0.30 > math.hypot(ox - ax, oy - ay) / 650.0 + 0.55:
                            continue
                    risk = min(1.0, max(0.0, (480.0 - _seg_pt_dist_cpu(ox, oy, stx, sty, enx, eny)) / 240.0)) if opp_valid else 0.0
                    batch_meta.append((s_id, axis, lane, sign, rear, s_coord, e_coord, r0x, r0y, r1x, r1y, stx, sty, enx, eny, eta, risk, length))

        if batch_meta and n_act > 0:
            M = len(batch_meta)
            arr = np.array(batch_meta, dtype=np.float32)
            ax_m = arr[:, 1:2]
            lane_m = arr[:, 2:3]
            sign_m = arr[:, 3:4]
            rear_m = arr[:, 4:5]
            sc_m = arr[:, 5:6]
            ec_m = arr[:, 6:7]
            r0x_m, r0y_m = arr[:, 7:8], arr[:, 8:9]
            r1x_m, r1y_m = arr[:, 9:10], arr[:, 10:11]
            stx_m, sty_m = arr[:, 11:12], arr[:, 12:13]
            enx_m, eny_m = arr[:, 13:14], arr[:, 14:15]
            len_m = arr[:, 17:18]

            # Vectorized VOI calculation across all M strips x 5 hotspots (replaces 80+ Python calls!)
            hs_x = np.array([[away_x, home_x, 1500.0, 1500.0, 1500.0]], dtype=np.float32)
            hs_y = np.array([[1000.0, 1000.0, 1000.0, 420.0, 1580.0]], dtype=np.float32)
            hs_r2 = np.array([[1150.0 ** 2, 1150.0 ** 2, 1050.0 ** 2, 1000.0 ** 2, 1000.0 ** 2]], dtype=np.float32)
            hs_w = np.array([float(summary[10]), float(summary[11]), 0.6 * float(summary[12]), 0.5 * float(summary[13]), 0.5 * float(summary[14])], dtype=np.float32)
            vdx = enx_m - np.float32(mx)
            vdy = eny_m - np.float32(my)
            vt = np.clip(((hs_x - np.float32(mx)) * vdx + (hs_y - np.float32(my)) * vdy) / np.maximum(np.float32(1.0), vdx * vdx + vdy * vdy), np.float32(0.0), np.float32(1.0))
            vd2 = (hs_x - np.float32(mx) - vt * vdx) ** 2 + (hs_y - np.float32(my) - vt * vdy) ** 2
            voi_v = (vd2 < hs_r2).astype(np.float32) @ hs_w

            px_r = px_a[None, :]
            py_r = py_a[None, :]
            p_u = np.where(ax_m == 0.0, px_r, py_r)
            p_v = np.where(ax_m == 0.0, py_r, px_r)
            lat = np.abs(p_v - lane_m)
            u = sign_m * p_u
            sw = (lat <= 180.0) & (u >= sign_m * sc_m + 145.0) & (u <= sign_m * ec_m + 183.5)

            ef = np.where(sw, np.clip((183.0 - lat) * np.float32(1.0 / 36.0), 0.2, 1.0) * cf_a[None, :], 0.0)
            push_cnt_v = ef.sum(axis=1)

            dx1, dy1 = r1x_m - r0x_m, r1y_m - r0y_m
            t1 = np.clip(((px_r - r0x_m) * dx1 + (py_r - r0y_m) * dy1) / np.maximum(1.0, dx1 * dx1 + dy1 * dy1), 0.0, 1.0)
            d1_sq = (px_r - r0x_m - t1 * dx1) ** 2 + (py_r - r0y_m - t1 * dy1) ** 2
            dx2, dy2 = stx_m - r1x_m, sty_m - r1y_m
            t2 = np.clip(((px_r - r1x_m) * dx2 + (py_r - r1y_m) * dy2) / np.maximum(1.0, dx2 * dx2 + dy2 * dy2), 0.0, 1.0)
            d2_sq = (px_r - r1x_m - t2 * dx2) ** 2 + (py_r - r1y_m - t2 * dy2) ** 2
            flank_hit_v = ((d1_sq < 27225.0) | (d2_sq < 27225.0)).sum(axis=1).astype(np.float32)

            ow = ow_a[None, :] * ef
            ew = ew_a[None, :] * ef
            packed = np.clip((u - rear_m) * 0.20, 0.0, 115.0)
            to = np.clip(ec_m + sign_m * (183.5 + packed), 33.5, len_m - 33.5)
            ppx = np.where(ax_m == 0.0, to, p_v)
            ppy = np.where(ax_m == 0.0, p_v, to)

            in_yg = (ppy > 733.5) & (ppy < 1266.5)
            n_o = in_yg & (ppx > home_left + 33.5) & (ppx < home_left + 366.5)
            n_e = in_yg & (ppx > opp_left + 33.5) & (ppx < opp_left + 366.5)
            w_o = was_own_a[None, :]
            w_e = was_opp_a[None, :]

            own_del_v = (ow * (n_o.astype(np.float32) - w_o.astype(np.float32))).sum(axis=1)
            opp_del_v = (ew * (n_e.astype(np.float32) - w_e.astype(np.float32))).sum(axis=1)
            prot_v = np.where(w_o & (~n_o), ow, 0.0).sum(axis=1)
            gold_v = np.where(n_o & (~w_o) & (ow > 0.30), ef, 0.0).sum(axis=1)

            dh_a = np.hypot(
                np.maximum(0.0, np.maximum(home_left + 40.0 - ppx, ppx - home_left - 360.0)),
                np.maximum(0.0, np.maximum(740.0 - ppy, ppy - 1260.0)),
            )
            dh_b = dist_home_a[None, :]
            prog_v = (ow * (dh_b - dh_a) * np.float32(1.0 / 1050.0)).sum(axis=1)
            dwa = np.minimum(ppy, 2000.0 - ppy)
            m_bury = sw & (d_wall_before_a[None, :] > 110.0) & (dwa < 95.0)
            m_clr = sw & (~m_bury) & w_e & (~n_e)
            exile_v = (
                np.where(m_bury, 0.9 * (ew - 1.15 * ow), 0.0)
                + np.where(m_clr, 0.35 * ew * np.hypot(ppx - px_r, ppy - py_r) * np.float32(1.0 / 450.0), 0.0)
            ).sum(axis=1)
            stage_v = np.where(sw & (~n_o) & (dh_a < 460.0) & (dh_b > dh_a + 100.0), ow, 0.0).sum(axis=1)
            m_sp = sw & (py_r > 733.5) & (py_r < 1266.5) & ((ppy < 700.0) | (ppy > 1300.0))
            spoil_v = np.where(m_sp, ew - 0.55 * ow, 0.0).sum(axis=1)

            for i in range(M):
                if push_cnt_v[i] < 0.18:
                    continue
                m = batch_meta[i]
                s_id = m[0]
                r0x, r0y, r1x, r1y, stx, sty, enx, eny, eta, risk = m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15], m[16]
                voi = float(voi_v[i])
                own_del, opp_del = float(own_del_v[i]), float(opp_del_v[i])
                net = own_del - opp_del
                progress, exile_delay, protect_loss = float(prog_v[i]), float(exile_v[i]), float(prot_v[i])
                flank_hit, push_cnt, gold_hits, stage_gain, spoil_gain = (
                    float(flank_hit_v[i]), float(push_cnt_v[i]), float(gold_v[i]), float(stage_v[i]), float(spoil_v[i])
                )
                is_gold_mode = (s_id == 10 or s_id == 11)
                if s_id == 0:
                    if own_del < 0.25 and progress < 0.4:
                        continue
                    sc = 1.45 * net + 0.40 * progress - 0.90 * protect_loss + 0.15 * voi - 0.16 * flank_hit - 0.45 * risk
                elif s_id == 1:
                    if own_del < 0.35:
                        continue
                    sc = 1.55 * net - 0.90 * protect_loss + 0.12 * voi - 0.14 * flank_hit - 0.40 * risk
                elif s_id == 3:
                    if opp_del >= -0.20:
                        continue
                    sc = -1.65 * opp_del + 0.95 * own_del + 0.75 * exile_delay - 0.85 * protect_loss + 0.12 * voi - 0.35 * risk
                elif s_id == 4:
                    if exile_delay < 2.2:
                        continue
                    sc = 0.65 * exile_delay + 0.80 * net - 0.85 * protect_loss + 0.10 * voi - 0.40 * risk
                elif s_id == 5:
                    if now < 82.0:
                        if stage_gain < 1.2:
                            continue
                        sc = 0.62 * stage_gain + 0.25 * exile_delay - 0.85 * protect_loss + 0.15 * voi - 0.30 * risk
                    else:
                        if own_del < 0.35:
                            continue
                        unrec = 1.75 if (rem - eta < 14.0) else 1.25
                        sc = unrec * 1.50 * net - 0.95 * protect_loss - 0.30 * risk
                elif s_id == 6:
                    if spoil_gain < 0.8 and exile_delay < 0.8:
                        continue
                    sc = 0.78 * spoil_gain + 0.45 * exile_delay + 0.65 * net - 0.80 * protect_loss - 0.45 * risk
                elif s_id == 9:
                    sc = 0.25 * push_cnt + 0.45 * progress + 0.30 * exile_delay + 0.70 * net - 0.80 * protect_loss - 0.25 * risk
                elif s_id == 10:
                    if gold_hits < 0.25:
                        continue
                    sc = (18.0 * min(1.0, gold_hits) - 0.18 * flank_hit - 0.50 * risk) / (0.20 + eta)
                else:
                    if spoil_gain < 0.30:
                        continue
                    sc = (3.0 * min(1.0, spoil_gain) - 0.40 * risk) / (0.35 + eta)
                if not is_gold_mode:
                    sc = sc / (0.60 + 0.42 * eta)
                if sc > self.best_score[s_id]:
                    self.best_score[s_id] = sc
                    self.best_route[s_id] = np.array([[r0x, r0y], [r1x, r1y], [stx, sty], [enx, eny], [enx, eny], [enx, eny]], dtype=np.float32)
                    self.best_aff[s_id] = np.array([1.0, net, max(0.0, exile_delay), min(4.0, voi), eta, risk], dtype=np.float32)
                    self.best_pphase[s_id] = 3

        return self.best_score, self.best_aff

    def execute(self, car_v2: np.ndarray, opp_kin: np.ndarray, now: float, chosen_skill: int, do_switch: bool):
        side = self.side
        mx, my = float(car_v2[0]), float(car_v2[1])
        opp_valid = float(opp_kin[0]) >= 0.0 and float(opp_kin[4]) < 1.5
        ox = float(opp_kin[0]) if opp_valid else -1000.0
        oy = float(opp_kin[1]) if opp_valid else -1000.0

        stalled = False
        if self.exec_skill >= 0 and now - float(self.exec_stall[0]) > 1.35:
            if math.hypot(mx - float(self.exec_stall[1]), my - float(self.exec_stall[2])) < 35.0:
                stalled = True
            self.exec_stall[:] = (now, mx, my)

        done_route = (self.exec_skill < 0) or (self.exec_phase >= WAYPOINTS) or (now >= float(self.exec_meta[1])) or stalled
        want_commit = done_route or bool(do_switch)

        if want_commit and 0 <= chosen_skill < N_SKILLS and self.best_aff[chosen_skill, 0] > 0.5:
            if self.exec_skill >= 0 and self.exec_skill != chosen_skill:
                self.switch_counts += 1
            self.exec_skill = int(chosen_skill)
            self.skill_usage[self.exec_skill] += 1
            self.exec_phase = 0
            self.exec_pphase = int(self.best_pphase[chosen_skill])
            self.exec_route[:] = self.best_route[chosen_skill]
            tot = 0.0
            px, py = mx, my
            for k in range(WAYPOINTS):
                nx, ny = float(self.exec_route[k, 0]), float(self.exec_route[k, 1])
                tot += math.hypot(nx - px, ny - py)
                px, py = nx, ny
            eta = float(self.best_aff[chosen_skill, 4])
            self.exec_meta[:] = (now, now + max(1.2, 1.45 * eta + 1.1), max(1.0, tot), tot, 0.0, 0.0)
            self.exec_stall[:] = (now, mx, my)
        elif done_route and not (0 <= chosen_skill < N_SKILLS and self.best_aff[chosen_skill, 0] > 0.5):
            self.exec_skill = -1
            self.exec_phase = WAYPOINTS
            self.exec_meta[4] = 1.0
            self.exec_meta[5] = 0.0
            tx, ty = 1500.0, (880.0 if side == 0 else 1120.0)
            ln = math.hypot(tx - mx, ty - my)
            if ln > 80.0:
                return ((tx - mx) / ln) * 0.45, ((ty - my) / ln) * 0.45
            return 0.0, 0.0

        k = self.exec_phase
        while k < WAYPOINTS and math.hypot(float(self.exec_route[k, 0]) - mx, float(self.exec_route[k, 1]) - my) < 34.0:
            k += 1
        self.exec_phase = k
        if k >= WAYPOINTS:
            self.exec_meta[4] = 1.0
            self.exec_meta[5] = 0.0
            return 0.0, 0.0

        rem_len = math.hypot(float(self.exec_route[k, 0]) - mx, float(self.exec_route[k, 1]) - my)
        for j in range(k + 1, WAYPOINTS):
            rem_len += math.hypot(float(self.exec_route[j, 0]) - float(self.exec_route[j - 1, 0]),
                                  float(self.exec_route[j, 1]) - float(self.exec_route[j - 1, 1]))
        tot_len = max(1.0, float(self.exec_meta[2]))
        self.exec_meta[3] = rem_len
        self.exec_meta[4] = min(1.0, max(0.0, 1.0 - rem_len / tot_len))
        self.exec_meta[5] = 1.0 if (k >= self.exec_pphase and self.exec_pphase < 5) else 0.0

        tx, ty = float(self.exec_route[k, 0]), float(self.exec_route[k, 1])
        dx, dy = tx - mx, ty - my
        dist = math.hypot(dx, dy)
        ux, uy = dx / max(dist, 0.1), dy / max(dist, 0.1)
        speed = min(650.0, min(dist / 0.15, math.sqrt(3600.0 * max(1.0, dist - 10.0))))
        ahx, ahy = mx + ux * min(dist, speed * 0.28), my + uy * min(dist, speed * 0.28)

        if opp_valid and _seg_blocked_cpu(mx, my, ahx, ahy, ox, oy, 328.0) and math.hypot(ahx - ox, ahy - oy) < math.hypot(mx - ox, my - oy):
            off = (mx - ox, my - oy)
            avoid_axis = 1 if abs(off[0]) > abs(off[1]) else 0
            s_dir = 1.0 if off[avoid_axis] >= 0.0 else -1.0
            if abs(off[avoid_axis]) < 10.0:
                s_dir = 1.0 if side == 0 else -1.0
            span = 3000.0 if avoid_axis == 0 else 2000.0
            me_c = mx if avoid_axis == 0 else my
            s_pos = min(span - 150.0, max(150.0, me_c + s_dir * 270.0))
            if abs(s_pos - me_c) < 50.0:
                avoid_axis = 1 - avoid_axis
                span = 3000.0 if avoid_axis == 0 else 2000.0
                me_c = mx if avoid_axis == 0 else my
                s_pos = min(span - 150.0, max(150.0, me_c + (1.0 if off[avoid_axis] >= 0.0 else -1.0) * 240.0))
            dest_x, dest_y = (s_pos, my) if avoid_axis == 0 else (mx, s_pos)
            evx, evy = dest_x - mx, dest_y - my
            evd = math.hypot(evx, evy)
            ux, uy = evx / max(evd, 1.0), evy / max(evd, 1.0)
            speed = min(380.0, evd / 0.15)
            self.exec_meta[1] = min(float(self.exec_meta[1]), now + 0.45)

        return ux * speed * 0.001, uy * speed * 0.001
