"""Deep-vision persistent 32-piece spatial belief map with cross-modal 2D LiDAR
swept-corridor invalidation, legal inventory value redistribution, and
Value-of-Information (VOI) active-perception hotspot estimation.

Single-robot NumPy implementation for onboard deployment.
"""
import math
import numpy as np


BELIEF_SLOTS = 32
BELIEF_DIM = 9    # x, y, team, value, age_s, conf, disturbed, ev_own, ev_opp
SUMMARY_DIM = 16  # own_g, opp_g, margin, fresh_cnt, total_cnt, unk_ratio, center_cnt,
                  # own_g_age, opp_g_age, phantom_opp, voi_opp_g, voi_own_g,
                  # voi_mid, voi_north, voi_south, voi_disturbed


# ---------------- Portable zero-CUDA NumPy parity implementation ----------------

def _fov_cpu(eye_x: float, eye_y: float, px: float, py: float) -> bool:
    ax = abs(px - eye_x)
    ay = abs(py - eye_y)
    fwd = max(ax, ay) - 150.0
    trans = min(ax, ay)
    return fwd > 0.0 and trans <= fwd * 0.90040404 and (fwd * fwd + trans * trans) <= 1350.0 * 1350.0


def _blocked_cpu(ex: float, ey: float, px: float, py: float, ox: float, oy: float) -> bool:
    near, far = 0.0, 1.0
    for e_c, p_c, o_c in ((ex, px, ox), (ey, py, oy)):
        origin = e_c - o_c
        delta = p_c - e_c
        if abs(delta) < 1e-7:
            if abs(origin) > 150.0:
                return False
        else:
            t1 = (-150.0 - origin) / delta
            t2 = (150.0 - origin) / delta
            near = max(near, min(t1, t2))
            far = min(far, max(t1, t2))
            if near > far:
                return False
    return near < 1.0 and far > 0.0


def _in_goal_cpu(px: float, py: float, team: int) -> bool:
    left = float(team) * 2600.0
    return (left + 33.5 < px < left + 366.5) and (733.5 < py < 1266.5)


def _seg_cheb_cpu(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = max(1.0, dx * dx + dy * dy)
    t = min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x, proj_y = ax + t * dx, ay + t * dy
    return max(abs(px - proj_x), abs(py - proj_y))


class BeliefStateCPU:
    """Exact single-robot NumPy mirror of BeliefStateGPU for zero-CUDA deployment."""

    def __init__(self, team: int):
        self.side = int(team)
        self.tracks = np.zeros((BELIEF_SLOTS, BELIEF_DIM), dtype=np.float32)
        self.misses = np.zeros(BELIEF_SLOTS, dtype=np.int32)
        self.prev_opp = np.array([-1.0, -1.0], dtype=np.float32)
        self.aux = np.zeros(4, dtype=np.float32)
        self.summary = np.zeros(SUMMARY_DIM, dtype=np.float32)
        self.reset()

    def reset(self):
        self.tracks.fill(0.0)
        self.tracks[:, 2] = -1.0
        self.tracks[:, 4] = -1.0
        self.misses.fill(0)
        self.prev_opp[:] = -1.0
        self.aux.fill(0.0)
        self.summary.fill(0.0)

    def update(self, car_v2: np.ndarray, detections: np.ndarray, new_cam: bool,
               dt_control: float = 0.15, coverage=None):
        side = self.side
        own_x, own_y = float(car_v2[0]), float(car_v2[1])
        opp_seen = float(car_v2[6]) > 0.5
        opp_x, opp_y = float(car_v2[2]), float(car_v2[3])
        opp_vx, opp_vy = float(car_v2[4]), float(car_v2[5])
        home_x, home_y = 200.0 + float(side) * 2600.0, 1000.0
        away_x, away_y = 2800.0 - float(side) * 2600.0, 1000.0
        decay = math.exp(-dt_control / 16.0)
        tr = self.tracks.tolist()
        ms = self.misses.tolist()

        for j in range(32):
            row = tr[j]
            age = row[4]
            if age >= 0.0:
                age += dt_control
                conf = row[5] * decay
                inside_self = age > 0.25 and abs(row[0] - own_x) < 168.0 and abs(row[1] - own_y) < 168.0
                if age > 22.0 or conf < 0.14 or inside_self:
                    row[4] = -1.0
                    row[5] = 0.0
                    row[6] = 0.0
                    ms[j] = 0
                else:
                    row[4] = age
                    row[5] = conf

        if new_cam and detections is not None:
            dets_list = detections.tolist() if isinstance(detections, np.ndarray) else detections
            delayed = []
            for det in dets_list:
                dx = det[0]
                if dx < 0.0:
                    continue
                dy, dteam, dval = det[1], det[2], det[3]
                best, empty, stale_slot = -1, -1, -1
                oldest_age = -1.0
                best_cost, second_cost = 1.0e8, 1.0e8
                for j in range(32):
                    row = tr[j]
                    age = row[4]
                    if age < 0.0:
                        if empty < 0:
                            empty = j
                        continue
                    if age > oldest_age:
                        oldest_age = age
                        stale_slot = j
                    if age < 0.001:
                        continue
                    ddx = dx - row[0]
                    ddy = dy - row[1]
                    if abs(ddx) > 95.0 or abs(ddy) > 95.0:
                        continue
                    dist = math.hypot(ddx, ddy)
                    pteam = row[2]
                    if dist > 95.0 or (dteam >= 0.0 and pteam >= 0.0 and dteam != pteam):
                        continue
                    pval = row[3]
                    if dval > 0.0 and pval > 0.0 and dval != pval:
                        dist += 38.0
                    if dist < best_cost:
                        second_cost = best_cost
                        best_cost = dist
                        best = j
                    elif dist < second_cost:
                        second_cost = dist
                if best < 0:
                    best = empty if empty >= 0 else stale_slot
                    if best < 0:
                        continue
                    tr[best][2] = -1.0
                    tr[best][3] = 0.0
                brow = tr[best]
                if dteam >= 0.0 or (second_cost - best_cost < 8.0 and brow[2] < 0.0):
                    brow[2] = dteam
                if dval > 0.0 or (second_cost - best_cost < 8.0 and brow[3] <= 0.0):
                    brow[3] = dval
                brow[0] = dx
                brow[1] = dy
                brow[4] = 0.0
                brow[5] = 1.0
                brow[6] = 0.0
                ms[best] = 0
                # Keep age at zero until all rows are matched so a slot can be
                # used only once and a delayed detection is not counted as a miss.
                if len(det) > 4 and det[4] > 0.0:
                    delayed.append((best, det[4]))

            for j in range(32):
                row = tr[j]
                if row[4] > 0.001:
                    px, py = row[0], row[1]
                    visible = (coverage(px, py) if coverage is not None
                               else _fov_cpu(own_x, own_y, px, py))
                    if visible and not (opp_seen and _blocked_cpu(own_x, own_y, px, py, opp_x, opp_y)):
                        ms[j] += 1
                        if ms[j] >= 2:
                            row[4] = -1.0
                            row[5] = 0.0
                            row[6] = 0.0
                            ms[j] = 0

            for slot, age in delayed:
                tr[slot][4] = age
                tr[slot][5] = math.exp(-age / 16.0)

        own_g_age = float(self.aux[0]) + dt_control
        opp_g_age = float(self.aux[1]) + dt_control
        phantom_opp = float(self.aux[2]) * math.exp(-dt_control / 35.0)
        own_g_dist = float(self.aux[3]) * math.exp(-dt_control / 20.0)

        def goal_visible(gx, gy):
            visible = (coverage(gx, gy) if coverage is not None
                       else _fov_cpu(own_x, own_y, gx, gy))
            return visible and not (opp_seen and _blocked_cpu(own_x, own_y, gx, gy, opp_x, opp_y))

        see_home = goal_visible(home_x, home_y)
        see_away = goal_visible(away_x, away_y)
        if see_home or (coverage is None and math.hypot(own_x - home_x, own_y - home_y) < 620.0):
            own_g_age = 0.0
            own_g_dist = 0.0
        if see_away or (coverage is None and math.hypot(own_x - away_x, own_y - away_y) < 620.0):
            opp_g_age = 0.0
            phantom_opp = 0.0

        if opp_seen:
            has_prev = float(self.prev_opp[0]) >= 0.0
            px0, py0 = float(self.prev_opp[0]), float(self.prev_opp[1])
            if has_prev and math.hypot(opp_x - px0, opp_y - py0) < 400.0:
                sx, sy = opp_x - px0, opp_y - py0
                for j in range(32):
                    row = tr[j]
                    if row[4] > 0.25:
                        tx, ty = row[0], row[1]
                        if _seg_cheb_cpu(tx, ty, px0, py0, opp_x, opp_y) <= 185.0:
                            row[6] = 1.0
                            row[5] *= 0.40
                            row[0] = min(2966.5, max(33.5, tx + 0.65 * sx))
                            row[1] = min(1966.5, max(33.5, ty + 0.65 * sy))
            self.prev_opp[0] = opp_x
            self.prev_opp[1] = opp_y

            if not see_away:
                d_away = math.hypot(opp_x - away_x, opp_y - away_y)
                approaching = (opp_vx * (away_x - opp_x) + opp_vy * (away_y - opp_y)) > 120.0 * max(1.0, d_away)
                if d_away < 700.0 and (approaching or d_away < 480.0):
                    phantom_opp = min(12.0, phantom_opp + 0.42)
            if not see_home:
                d_home = math.hypot(opp_x - home_x, opp_y - home_y)
                if d_home < 650.0:
                    own_g_dist = min(1.0, own_g_dist + 0.25)
                    for j in range(32):
                        row = tr[j]
                        if row[4] > 0.25 and _in_goal_cpu(row[0], row[1], side):
                            row[5] *= 0.86
                            row[6] = 1.0
        else:
            self.prev_opp[:] = -1.0

        self.aux[:] = (own_g_age, opp_g_age, phantom_opp, own_g_dist)

        known_val_own = known_cnt_own = known_val_opp = known_cnt_opp = 0.0
        for j in range(32):
            row = tr[j]
            if row[4] >= 0.0 and row[5] >= 0.45:
                tm, val = row[2], row[3]
                if val > 0.0 and tm >= 0.0:
                    if int(tm) == side:
                        known_val_own += val
                        known_cnt_own += 1.0
                    else:
                        known_val_opp += val
                        known_cnt_opp += 1.0
        rem_own = min(5.5, max(0.9, (45.0 - known_val_own) / max(1.0, 16.0 - known_cnt_own)))
        rem_opp = min(5.5, max(0.9, (45.0 - known_val_opp) / max(1.0, 16.0 - known_cnt_opp)))
        rem_any = 0.5 * (rem_own + rem_opp)

        own_g_ev = opp_g_ev = fresh_cnt = total_cnt = unk_cnt = center_cnt = 0.0
        voi_mid = voi_north = voi_south = voi_dist = 0.0
        for j in range(32):
            row = tr[j]
            age = row[4]
            if age < 0.0:
                row[7] = 0.0
                row[8] = 0.0
                continue
            px, py, tm, val, _, conf, dflag = row[0], row[1], row[2], row[3], age, row[5], row[6]
            if tm < 0.0:
                ev_o = ev_e = 0.5 * (val if val > 0.0 else rem_any)
            elif int(tm) == side:
                ev_o = val if val > 0.0 else rem_own
                ev_e = 0.0
            else:
                ev_o = 0.0
                ev_e = val if val > 0.0 else rem_opp
            row[7] = ev_o
            row[8] = ev_e
            total_cnt += 1.0
            if age <= 0.5:
                fresh_cnt += 1.0
            if tm < 0.0 or val <= 0.0:
                unk_cnt += 1.0
            if abs(px - 1500.0) < 420.0 and abs(py - 1000.0) < 420.0:
                center_cnt += 1.0
            if _in_goal_cpu(px, py, side):
                own_g_ev += ev_o * conf
            if _in_goal_cpu(px, py, 1 - side):
                opp_g_ev += ev_e * conf
            uncert = (1.0 - conf) + (0.35 if val <= 0.0 else 0.0) + 0.8 * dflag
            weight = (ev_o + ev_e) * uncert
            if abs(px - 1500.0) < 550.0 and abs(py - 1000.0) < 420.0:
                voi_mid += weight
            if py < 700.0:
                voi_north += weight
            if py > 1300.0:
                voi_south += weight
            if dflag > 0.5:
                voi_dist += ev_o + ev_e

        self.tracks[:] = tr
        self.misses[:] = ms

        missing_pool = max(0.0, 32.0 - total_cnt) / 32.0
        voi_opp_goal = min(3.0, max(0.0, opp_g_age / 14.0 + phantom_opp / 6.0 + 0.4 * missing_pool))
        voi_own_goal = min(3.0, max(0.0, own_g_age / 20.0 + 1.5 * own_g_dist))
        voi_mid = min(3.0, max(0.0, voi_mid / 18.0 + 0.9 * missing_pool))
        voi_north = min(3.0, max(0.0, voi_north / 14.0))
        voi_south = min(3.0, max(0.0, voi_south / 14.0))
        voi_dist = min(3.0, max(0.0, voi_dist / 12.0))
        est_opp_g = opp_g_ev + 0.55 * phantom_opp

        self.summary[:] = (
            own_g_ev, est_opp_g, own_g_ev - est_opp_g, fresh_cnt, total_cnt,
            unk_cnt / max(1.0, total_cnt), center_cnt, own_g_age, opp_g_age,
            phantom_opp, voi_opp_goal, voi_own_goal, voi_mid, voi_north, voi_south, voi_dist,
        )
        return self.tracks, self.summary
