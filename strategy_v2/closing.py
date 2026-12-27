"""Regulation-only experiments over V2 options. All input is local to one robot.

References: Nav2 regulated pure pursuit approachVelocityConstraint and Wait,
B-Human behavior state machines. See the experiment report for sources.
The thresholds are experimental for the 300 mm car, not upstream constants.
"""
import warp as wp

from strategy_v2.skills import SkillLibraryGPU, _seg_blocked_car


# Factorial ablations. Guard waits after delivery. Stage waits *before* delivery.
PROFILES = {"base": 0, "brake": 1, "guard": 2, "guard_slow": 3,
            "stage": 4, "stage_slow": 5, "rush_guard": 10, "rush_stage": 12,
            "rush": 8, "scatter_guard": 18, "exile_guard": 34,
            "bank8": 66, "bank14": 258, "bank4": 514, "rush_bank8": 74,
            "counter": 130, "late_counter": 1026, "bank_counter": 194,
            "rush_bank14": 266, "rush_bank4": 522,
            "after20": 2050, "after40": 4098, "after20_bank4": 2562,
            "after20_bank8": 2114, "after40_bank4": 4610,
            "decay": 8194, "bank_late_counter": 1090}


@wp.kernel(enable_backward=False)
def _opening(profile: wp.array2d(dtype=int), ticks: wp.array(dtype=int),
             aff: wp.array4d(dtype=float), current: wp.array2d(dtype=int),
             phase: wp.array2d(dtype=int), meta: wp.array3d(dtype=float),
             proposed: wp.array2d(dtype=int), change: wp.array2d(dtype=int)):
    w, side = wp.tid()
    flags = profile[w, side]
    if (flags & (128 + 1024)) != 0:
        release = wp.where((flags & 128) != 0, 21600, 22500)
        if ticks[w] >= release and aff[w, side, 3, 0] > 0.5:
            proposed[w, side] = 3
            change[w, side] = wp.where(current[w, side] == 3, 0, 1)
    if (flags & (8 + 16 + 32)) == 0 or ticks[w] >= 2400:
        return
    option = int(0)
    if (flags & 16) != 0:
        option = 9
    elif (flags & 32) != 0:
        option = 4
    if aff[w, side, option, 0] > 0.5:
        proposed[w, side] = option
        if current[w, side] != option and meta[w, side, 5] < 0.5:
            change[w, side] = 1
    if phase[w, side] < 6 and current[w, side] == option:
        change[w, side] = 0


@wp.func
def _approach(speed: float, remaining: float):
    # Nav2 approachVelocityConstraint on a straight final segment, mm, m/s.
    scaled = speed * wp.min(1.0, remaining / 300.0)
    return wp.min(speed, wp.max(0.12, scaled))


@wp.kernel(enable_backward=False)
def _closing(profile: wp.array2d(dtype=int), state: wp.array3d(dtype=float),
             active: wp.array(dtype=int), ticks: wp.array(dtype=int),
             car: wp.array3d(dtype=float), kin: wp.array3d(dtype=float),
             summary: wp.array3d(dtype=float), skill: wp.array2d(dtype=int),
             phase: wp.array2d(dtype=int), route: wp.array4d(dtype=float),
             cmd: wp.array2d(dtype=float)):
    w, side = wp.tid()
    flags = profile[w, side]
    if flags == 0 or active[w] == 0:
        return
    me = wp.vec2(car[w, side, 0], car[w, side, 1])
    opp = wp.vec2(kin[w, side, 0], kin[w, side, 1])
    seen = opp[0] >= 0.0 and kin[w, side, 4] < 1.5
    i = side * 2
    now = float(ticks[w]) * 0.005
    depth = wp.where(side == 0, me[0], 3000.0 - me[0])
    sign = wp.where(side == 0, -1.0, 1.0)
    mode = int(state[w, side, 0])
    s = skill[w, side]
    k = phase[w, side]
    end = wp.vec2(route[w, side, 5, 0], route[w, side, 5, 1])
    end_depth = wp.where(side == 0, end[0], 3000.0 - end[0])
    scoring = (s == 0 or s == 1 or s == 2 or s == 5) and end_depth < 500.0 and wp.abs(end[1] - 1000.0) < 270.0
    final_leg = (s == 2 and k == 5) or (s != 2 and k == 3)
    velocity = wp.vec2(cmd[w, i], cmd[w, i + 1])
    # Counter experiments only: reopen BR2, prioritize legal clears of observed
    # opponent pieces. No movement toward the opposing car is requested here.
    if ((flags & 128) != 0 and now >= 108.0) or ((flags & 1024) != 0 and now >= 112.5):
        mode = 4
    if mode == 0 and (flags & 2) != 0:
        # Wait at our own delivery point, never approach or push the opponent.
        arrived = scoring and k >= 6 and wp.length(me - end) < 50.0
        observed = summary[w, side, 0] >= 0.75 and summary[w, side, 2] > 0.0
        threshold = wp.where((flags & 64) != 0, 8.0, wp.where((flags & 256) != 0, 14.0, 4.0))
        decision = arrived or observed
        if (flags & (64 + 256 + 512)) != 0:
            decision = summary[w, side, 0] >= threshold and summary[w, side, 2] > 0.0
        if (flags & 2048) != 0 and now < 20.0:
            decision = False
        if (flags & 4096) != 0 and now < 40.0:
            decision = False
        if (flags & 8192) != 0:
            required = wp.where(now < 20.0, 14.0, wp.where(now < 40.0, 8.0, 4.0))
            decision = summary[w, side, 0] >= required and summary[w, side, 2] > 0.0
        if depth < 480.0 and wp.abs(me[1] - 1000.0) <= 260.0 and decision:
            mode = 1
            state[w, side, 1] = now
    if mode == 0 and (flags & 4) != 0:
        if scoring and final_leg and now < 115.0 and depth >= 790.0 and depth < 1000.0 and wp.abs(me[1] - end[1]) < 80.0 and velocity[0] * sign > 0.1:
            mode = 2
            state[w, side, 1] = now
            state[w, side, 2] = end[0]
            state[w, side, 3] = end[1]
    if mode == 2 and now >= 117.6:
        mode = 3
    if mode == 3:
        end = wp.vec2(state[w, side, 2], state[w, side, 3])
        d = end - me
        distance = wp.length(d)
        if distance < 34.0 or d[0] * sign <= 0.0 or wp.abs(d[1]) > 160.0:
            mode = 1
        elif seen and _seg_blocked_car(me, end, opp, 328.0):
            velocity = wp.vec2(0.0, 0.0)
        else:
            speed = wp.min(650.0, wp.min(distance / 0.15, wp.sqrt(3600.0 * wp.max(1.0, distance - 10.0))))
            velocity = d * (speed * 0.001 / distance)
    if mode == 1 or mode == 2:
        velocity = wp.vec2(0.0, 0.0)
    elif (flags & 1) != 0 and (mode == 3 or (scoring and final_leg)):
        v = wp.length(velocity)
        if v > 0.0:
            velocity *= _approach(v, wp.length(end - me)) / v
    state[w, side, 0] = float(mode)
    cmd[w, i] = velocity[0]
    cmd[w, i + 1] = velocity[1]


class ClosingSkills(SkillLibraryGPU):
    def __init__(self, nworld, device="cuda:0"):
        self.state = wp.zeros((nworld, 2, 4), dtype=float, device=device)
        self.profile = wp.zeros((nworld, 2), dtype=int, device=device)
        self._chosen = wp.empty((nworld, 2), dtype=int, device=device)
        self._switch = wp.empty((nworld, 2), dtype=int, device=device)
        super().__init__(nworld, device=device)

    def configure(self, assignments):
        if len(assignments) != self.n:
            raise ValueError("One pair of profiles per world required")
        self.profile.assign([[PROFILES[r], PROFILES[w]] for r, w in assignments])

    def reset(self):
        super().reset()
        self.state.zero_()

    def evaluate(self, cars_v2, tracks, summary, opp_kin, ticks, active, golden=False):
        self._summary = summary
        self._golden = golden
        return super().evaluate(cars_v2, tracks, summary, opp_kin, ticks, active, golden)

    def execute(self, cars_v2, opp_kin, ticks, active, side_mask, chosen_skill, do_switch, cmd):
        if self._golden:
            return super().execute(cars_v2, opp_kin, ticks, active, side_mask, chosen_skill, do_switch, cmd)
        # Never write the high-level decision buffers cached for the next tick.
        wp.copy(self._chosen, chosen_skill)
        wp.copy(self._switch, do_switch)
        wp.launch(_opening, (self.n, 2), [self.profile, ticks, self.best_aff, self.exec_skill,
                  self.exec_phase, self.exec_meta, self._chosen, self._switch], device=self.dev)
        super().execute(cars_v2, opp_kin, ticks, active, side_mask, self._chosen, self._switch, cmd)
        wp.launch(_closing, (self.n, 2), [self.profile, self.state, active, ticks, cars_v2,
                  opp_kin, self._summary, self.exec_skill, self.exec_phase, self.exec_route, cmd], device=self.dev)
        return cmd
