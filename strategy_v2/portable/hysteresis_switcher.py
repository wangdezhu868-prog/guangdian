"""Stage 1 Opportunity-Cost Hysteresis Switcher & Tactical Specialist Controllers.

Grounded in Option-Critic deliberation/opportunity-cost switching (Harb et al., AAAI 2018)
and online Bayesian opponent counter-selection (Deep BPR+, Zheng et al., NeurIPS 2018).
Provides both GPU Warp batched kernels and an exact CPU NumPy mirror.
"""
import numpy as np

from .skills import BAD_SCORE, N_SKILLS, WAYPOINTS


# Archetype -> Skill counter-weighting matrix [6 archetypes x 12 skills].
# Rows: rusher, raider_poacher, exile_sweeper, interceptor, guard_camper, adaptive_switcher
# Cols: return_x, wall_slide, l_combo, exile_clear, king_exile, stage_buzzer,
#       tempo_intercept, shadow_guard, active_recon, scatter, gold_blitz, gold_spoil
COUNTER_MATRIX = np.array([
    # 0 rusher: raid/exile their fast goals, intercept lanes, recon enemy goal
    [0.95, 1.10, 1.05, 1.65, 1.25, 0.90, 1.15, 0.80, 1.30, 0.70, 1.0, 1.0],
    # 1 raider_poacher: stage outside goal & buzzer-beater! counter-exile their goal + shadow guard
    [0.85, 1.20, 1.15, 1.40, 1.20, 1.60, 1.10, 1.25, 1.10, 0.80, 1.0, 1.0],
    # 2 exile_sweeper: score cleanly fast with L-combo & wall-slide, intercept their sweepers
    [1.35, 1.35, 1.40, 1.10, 0.75, 1.00, 1.30, 0.95, 0.95, 0.75, 1.0, 1.0],
    # 3 interceptor: fast wall-slide/L-combo around midfield, exile their king, recon flanks
    [1.05, 1.40, 1.30, 1.30, 1.20, 1.25, 0.90, 0.95, 1.15, 0.95, 1.0, 1.0],
    # 4 guard_camper: exile-bury their midfield kings, outscore with return/L-combo + wall-slide
    [1.30, 1.35, 1.35, 1.10, 1.35, 1.10, 0.85, 0.75, 1.05, 0.85, 1.0, 1.0],
    # 5 adaptive_switcher: balanced high-tempo offense + deep exile + endgame buzzer-beater
    [1.15, 1.25, 1.25, 1.45, 1.20, 1.30, 1.15, 1.10, 1.15, 0.80, 1.0, 1.0],
], dtype=np.float32)


# Preset V2 agent modes for specialist baselines and Stage 1 switcher:
#  0: v2_hysteresis       - Full adaptive opportunity-cost hysteresis + BPR counter-matrix
#  1: v2_exile_raider     - Prioritizes deep exile_clear + king_exile + active_recon + return
#  2: v2_stage_buzzer     - Prioritizes stage_buzzer_beater + wall_slide + shadow_guard
#  3: v2_combo_scorer     - Prioritizes return_x + wall_slide_return + l_combo_score
#  4: v2_tempo_disruptor  - Prioritizes tempo_intercept + exile_clear + king_exile
#  5: v2_shadow_defender  - Prioritizes return_x + wall_slide + shadow_guard + exile_clear
V2_MODE_NAMES = (
    "v2_hysteresis",
    "v2_exile_raider",
    "v2_stage_buzzer",
    "v2_combo_scorer",
    "v2_tempo_disruptor",
    "v2_shadow_defender",
)
V2_MODE_ID = {n: i for i, n in enumerate(V2_MODE_NAMES)}


class HysteresisSwitcherCPU:
    """Exact single-robot NumPy mirror of HysteresisSwitcherGPU."""

    def __init__(self, mode_name: str = "v2_hysteresis"):
        self.mode = V2_MODE_ID[mode_name]
        self.prev_margin = 0.0

    def reset(self):
        self.prev_margin = 0.0

    def select(self, now: float, golden: bool, summary: np.ndarray, opp_post: np.ndarray, skills_cpu):
        mode = self.mode
        margin = float(summary[2])
        own_g = float(summary[0])
        opp_g = float(summary[1])
        goal_shock = abs(margin - self.prev_margin) >= 2.5
        self.prev_margin = margin

        best_u = BAD_SCORE
        best_s = -1
        cur_s = skills_cpu.exec_skill
        cur_u = BAD_SCORE

        for s in range(N_SKILLS):
            if skills_cpu.best_aff[s, 0] < 0.5:
                continue
            raw = float(skills_cpu.best_score[s])
            if golden:
                if s == 10:
                    w_mult = 1.65
                elif s == 11:
                    w_mult = 1.25
                elif s in (0, 1, 2):
                    w_mult = 0.85
                elif s == 8:
                    w_mult = 0.55
                else:
                    w_mult = 0.40
                u = raw * w_mult
            else:
                if mode == 0:
                    mult = float(np.dot(opp_post, COUNTER_MATRIX[:, s]))
                    if now < 82.0:
                        if s in (3, 4):
                            mult *= 1.15
                        if s == 5 and float(opp_post[1]) > 0.25:
                            mult *= 1.25
                    elif now >= 88.0:
                        if s in (0, 1, 2, 5):
                            mult *= 1.35
                        if s == 3 and (margin <= 0.5 or opp_g >= 2.0):
                            mult *= 1.45
                        if s == 7 and margin >= 1.5 and own_g >= 2.0:
                            mult *= 1.55
                    if margin < -1.5 and s in (0, 1, 2, 3):
                        mult *= 1.25
                    if margin > 2.5 and now > 75.0 and s in (4, 7):
                        mult *= 1.30
                    if (float(summary[9]) >= 1.5 or float(summary[10]) > 1.55) and s == 8 and now < 110.0:
                        mult *= 1.45
                elif mode == 1:
                    mult = 2.00 if s == 3 else (1.40 if s in (4, 8) else (1.05 if s <= 2 else 0.35))
                elif mode == 2:
                    mult = 1.95 if s == 5 else (1.35 if s in (1, 7) else (1.25 if s == 3 else 0.55))
                elif mode == 3:
                    mult = 1.75 if s <= 2 else (1.10 if s == 3 else (0.70 if s == 8 else 0.30))
                elif mode == 4:
                    mult = 1.90 if s == 6 else (1.45 if s in (3, 4) else (0.95 if s <= 2 else 0.40))
                else:
                    mult = 1.85 if s == 7 else (1.25 if s in (0, 1, 3) else 0.45)
                u = raw * mult

            if s == cur_s:
                cur_u = u
            if u > best_u:
                best_u = u
                best_s = s

        in_push = float(skills_cpu.exec_meta[5]) > 0.5
        progress = float(skills_cpu.exec_meta[4])
        elapsed_in = now - float(skills_cpu.exec_meta[0])
        route_done = (cur_s < 0) or (skills_cpu.exec_phase >= WAYPOINTS) or (now >= float(skills_cpu.exec_meta[1]))

        if route_done:
            return best_s, True
        if best_s == cur_s or best_s < 0 or in_push:
            return best_s, False
        if cur_s == 8 or cur_s == 7:
            do_sw = (best_s in (0, 1, 2, 3, 5, 10)) and (best_u > max(0.8, cur_u + 0.25))
            return best_s, do_sw
        if elapsed_in < 1.495:
            return best_s, False
        ref_u = cur_u if cur_u > BAD_SCORE * 0.5 else 2.2
        tau = 2.60 + 1.80 * progress
        if goal_shock:
            tau = max(0.90, tau - 1.50)
        if golden:
            tau = 1.60
        return best_s, ((best_u - ref_u) > tau)
