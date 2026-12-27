"""Stage 1 Opportunity-Cost Hysteresis Switcher & Tactical Specialist Controllers.

Grounded in Option-Critic deliberation/opportunity-cost switching (Harb et al., AAAI 2018)
and online Bayesian opponent counter-selection (Deep BPR+, Zheng et al., NeurIPS 2018).
Provides both GPU Warp batched kernels and an exact CPU NumPy mirror.
"""
import numpy as np
import warp as wp

from strategy_v2.opponent_model import N_ARCHETYPES
from strategy_v2.skills import BAD_SCORE, N_SKILLS, SKILL_ID, WAYPOINTS
from strategy_v2.portable.hysteresis_switcher import (
    COUNTER_MATRIX, V2_MODE_NAMES, V2_MODE_ID, HysteresisSwitcherCPU,
)


@wp.kernel(enable_backward=False)
def _select_hysteresis_kernel(
    mode_ids: wp.array2d(dtype=int),
    side_mask: wp.array2d(dtype=int),
    active: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    golden: int,
    summary: wp.array3d(dtype=float),
    opp_post: wp.array3d(dtype=float),
    best_score: wp.array3d(dtype=float),
    best_aff: wp.array4d(dtype=float),
    exec_skill: wp.array2d(dtype=int),
    exec_phase: wp.array2d(dtype=int),
    exec_meta: wp.array3d(dtype=float),
    counter_mat: wp.array2d(dtype=float),
    prev_margin: wp.array2d(dtype=float),
    chosen_skill: wp.array2d(dtype=int),
    do_switch: wp.array2d(dtype=int),
):
    w, side = wp.tid()
    if active[w] == 0 or side_mask[w, side] == 0:
        return
    mode = mode_ids[w, side]
    now = float(ticks[w]) * 0.005
    margin = summary[w, side, 2]
    own_g = summary[w, side, 0]
    opp_g = summary[w, side, 1]
    goal_shock = wp.abs(margin - prev_margin[w, side]) >= 2.5
    prev_margin[w, side] = margin

    # Compute opponent-conditioned skill utility for all 12 skills.
    best_u = float(BAD_SCORE)
    best_s = int(-1)
    cur_s = exec_skill[w, side]
    cur_u = float(BAD_SCORE)

    for s in range(N_SKILLS):
        if best_aff[w, side, s, 0] < 0.5:
            continue
        raw = best_score[w, side, s]
        if golden != 0:
            # Dedicated Golden Goal logic: strongly prefer gold_blitz (10) / gold_spoil (11) / l_combo (2)
            w_mult = float(0.4)
            if s == 10:
                w_mult = 1.65
            elif s == 11:
                w_mult = 1.25
            elif s == 2 or s == 1 or s == 0:
                w_mult = 0.85
            elif s == 8:
                w_mult = 0.55
            u = raw * w_mult
        else:
            # Regular 120s match: blend opponent posterior counter-weights + clock/margin phase.
            mult = float(0.0)
            if mode == 0:
                for a in range(N_ARCHETYPES):
                    mult += opp_post[w, side, a] * counter_mat[a, s]
                # Clock & score-margin conditioning (McMillen & Veloso 2008).
                if now < 82.0:
                    if s == 3 or s == 4:
                        mult *= 1.15
                    if s == 5 and opp_post[w, side, 1] > 0.25:
                        mult *= 1.25
                elif now >= 88.0:
                    if s == 5 or s == 0 or s == 1 or s == 2:
                        mult *= 1.35
                    if s == 3 and (margin <= 0.5 or opp_g >= 2.0):
                        mult *= 1.45
                    if s == 7 and margin >= 1.5 and own_g >= 2.0:
                        mult *= 1.55
                if margin < -1.5 and (s == 3 or s == 0 or s == 1 or s == 2):
                    mult *= 1.25
                if margin > 2.5 and now > 75.0 and (s == 7 or s == 4):
                    mult *= 1.30
                if (summary[w, side, 9] >= 1.5 or summary[w, side, 10] > 1.55) and s == 8 and now < 110.0:
                    mult *= 1.45
            elif mode == 1:  # v2_exile_raider
                mult = wp.where(s == 3, 2.00, wp.where(s == 4 or s == 8, 1.40, wp.where(s <= 2, 1.05, 0.35)))
            elif mode == 2:  # v2_stage_buzzer
                mult = wp.where(s == 5, 1.95, wp.where(s == 1 or s == 7, 1.35, wp.where(s == 3, 1.25, 0.55)))
            elif mode == 3:  # v2_combo_scorer
                mult = wp.where(s <= 2, 1.75, wp.where(s == 3, 1.10, wp.where(s == 8, 0.70, 0.30)))
            elif mode == 4:  # v2_tempo_disruptor
                mult = wp.where(s == 6, 1.90, wp.where(s == 3 or s == 4, 1.45, wp.where(s <= 2, 0.95, 0.40)))
            else:  # 5: v2_shadow_defender
                mult = wp.where(s == 7, 1.85, wp.where(s <= 1 or s == 3, 1.25, 0.45))

            u = raw * mult

        if s == cur_s:
            cur_u = u
        if u > best_u:
            best_u = u
            best_s = s

    chosen_skill[w, side] = best_s

    # Opportunity-Cost Hysteresis Switching Gate (Option-Critic deliberation cost).
    # CRITICAL: Never abort a committed pushing skill just because cur_s re-evaluated from
    # a mid-detour position temporarily loses feasibility! Only preempt a non-contact scout/guard
    # or interrupt transit when a massively better opportunity / goal shock appears.
    in_push = exec_meta[w, side, 5] > 0.5
    progress = exec_meta[w, side, 4]
    elapsed_in = now - exec_meta[w, side, 0]
    route_done = (cur_s < 0) or (exec_phase[w, side] >= WAYPOINTS) or (now >= exec_meta[w, side, 1])

    if route_done:
        do_switch[w, side] = 1
        return
    if best_s == cur_s or best_s < 0:
        do_switch[w, side] = 0
        return
    # Never abort an active contact push mid-stroke!
    if in_push:
        do_switch[w, side] = 0
        return
    # Non-contact recon (8) or guard (7) may switch promptly as soon as a real pushing skill appears.
    if cur_s == 8 or cur_s == 7:
        if (best_s <= 3 or best_s == 5 or best_s == 10) and best_u > wp.max(0.8, cur_u + 0.25):
            do_switch[w, side] = 1
        else:
            do_switch[w, side] = 0
        return
    # Active pushing skill in transit: protect committed route unless minimum 1.5s elapsed AND
    # a major goal shock or massively higher-value scoring/clearing strip emerges.
    if elapsed_in < 1.495:
        do_switch[w, side] = 0
        return
    ref_u = wp.where(cur_u > BAD_SCORE * 0.5, cur_u, 2.2)
    tau = 2.60 + 1.80 * progress
    if goal_shock:
        tau = wp.max(0.90, tau - 1.50)
    if golden != 0:
        tau = 1.60
    if (best_u - ref_u) > tau:
        do_switch[w, side] = 1
    else:
        do_switch[w, side] = 0


class HysteresisSwitcherGPU:
    """Batched CUDA Stage 1 switcher supporting all 6 V2 heuristic/specialist modes."""

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.n = int(nworld)
        self.mode_ids = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self.side_mask = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self.counter_mat = wp.array(COUNTER_MATRIX, dtype=float, device=self.dev)
        self.prev_margin = wp.zeros((self.n, 2), dtype=float, device=self.dev)
        self.chosen_skill = wp.full((self.n, 2), -1, dtype=int, device=self.dev)
        self.do_switch = wp.zeros((self.n, 2), dtype=int, device=self.dev)

    def configure(self, assignments):
        """assignments: list of length nworld of (red_mode_or_None, white_mode_or_None)."""
        modes = np.zeros((self.n, 2), dtype=np.int32)
        mask = np.zeros((self.n, 2), dtype=np.int32)
        for w, pair in enumerate(assignments):
            for side in range(2):
                name = pair[side]
                if name:
                    modes[w, side] = V2_MODE_ID[name]
                    mask[w, side] = 1
        self.mode_ids.assign(modes)
        self.side_mask.assign(mask)
        self.reset()

    def reset(self):
        self.prev_margin.zero_()
        self.chosen_skill.fill_(-1)
        self.do_switch.zero_()

    def select(self, active, ticks, golden: bool, summary, opp_post, skills_gpu):
        wp.launch(
            _select_hysteresis_kernel,
            (self.n, 2),
            [
                self.mode_ids, self.side_mask, active, ticks, int(golden),
                summary, opp_post, skills_gpu.best_score, skills_gpu.best_aff,
                skills_gpu.exec_skill, skills_gpu.exec_phase, skills_gpu.exec_meta,
                self.counter_mat, self.prev_margin, self.chosen_skill, self.do_switch,
            ],
            device=self.dev,
        )
        return self.chosen_skill, self.do_switch
