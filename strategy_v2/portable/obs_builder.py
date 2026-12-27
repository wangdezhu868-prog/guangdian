"""Team-symmetric, permutation-invariant 122-dim observation builder (NumPy).

Strictly uses only local robot observations, persistent belief summary, 2D LiDAR
opponent kinematics/posterior, and per-skill geometric affordances. Never reads
ground-truth physics state or opponent private observations.
"""
import math
import numpy as np

from .skills import AFF_DIM, N_SKILLS


OBS_DIM = 122  # 10 + 6 + 6 + 12 + 72 + 4 + 12


def build_obs_cpu(side: int, car_v2: np.ndarray, summary: np.ndarray, opp_post: np.ndarray,
                  opp_kin: np.ndarray, skills_cpu, now: float, golden: bool):
    """Exact single-robot NumPy mirror of _build_obs_kernel."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    mask = np.zeros(N_SKILLS, dtype=np.float32)
    limit_s = 60.0 if golden else 120.0
    mx, my = float(car_v2[0]), float(car_v2[1])
    away_x = 2800.0 - float(side) * 2600.0
    fwd_sign = 1.0 if side == 0 else -1.0

    obs[0] = min(1.0, max(0.0, now / limit_s))
    obs[1] = min(1.0, max(0.0, (limit_s - now) / limit_s))
    obs[2] = 1.0 if golden else 0.0
    obs[3] = min(3.0, max(0.0, float(summary[0]) / 15.0))
    obs[4] = min(3.0, max(0.0, float(summary[1]) / 15.0))
    obs[5] = min(3.0, max(-3.0, float(summary[2]) / 15.0))
    obs[6] = min(2.0, max(0.0, float(summary[3]) / 16.0))
    obs[7] = min(1.0, max(0.0, float(summary[4]) / 32.0))
    obs[8] = min(1.0, max(0.0, float(summary[5])))
    obs[9] = min(2.0, max(0.0, float(summary[6]) / 16.0))

    own_x_norm = mx / 3000.0 if side == 0 else (1.0 - mx / 3000.0)
    obs[10] = min(1.0, max(0.0, own_x_norm))
    obs[11] = min(1.0, max(-1.0, (my - 1000.0) / 1000.0))
    obs[12] = min(2.0, max(0.0, float(summary[7]) / 20.0))
    obs[13] = min(2.0, max(0.0, float(summary[8]) / 20.0))
    obs[14] = min(2.0, max(0.0, float(summary[9]) / 10.0))
    obs[15] = min(1.5, max(0.0, math.hypot(mx - away_x, my - 1000.0) / 3000.0))

    obs[16:22] = np.clip(summary[10:16] / 3.0, 0.0, 1.0)

    opp_valid = float(opp_kin[0]) >= 0.0 and float(opp_kin[4]) < 1.8
    obs[22] = 1.0 if opp_valid else 0.0
    if opp_valid:
        obs[23] = min(1.0, max(-1.0, fwd_sign * (float(opp_kin[0]) - mx) / 3000.0))
        obs[24] = min(1.0, max(-1.0, (float(opp_kin[1]) - my) / 2000.0))
        obs[25] = min(1.5, max(-1.5, fwd_sign * float(opp_kin[2]) / 650.0))
        obs[26] = min(1.5, max(-1.5, float(opp_kin[3]) / 650.0))
    obs[27] = min(1.0, max(0.0, float(opp_kin[7])))
    obs[28:34] = opp_post

    for s in range(N_SKILLS):
        base = 34 + s * AFF_DIM
        feas = 1.0 if skills_cpu.best_aff[s, 0] > 0.5 else 0.0
        mask[s] = feas
        obs[base + 0] = feas
        obs[base + 1] = min(2.0, max(-2.0, float(skills_cpu.best_aff[s, 1]) / 10.0)) * feas
        obs[base + 2] = min(2.0, max(0.0, float(skills_cpu.best_aff[s, 2]) / 8.0)) * feas
        obs[base + 3] = min(2.0, max(0.0, float(skills_cpu.best_aff[s, 3]) / 3.0)) * feas
        obs[base + 4] = min(2.0, max(0.0, float(skills_cpu.best_aff[s, 4]) / 10.0)) * feas
        obs[base + 5] = min(1.0, max(0.0, float(skills_cpu.best_aff[s, 5]))) * feas
    if mask.sum() < 0.5:
        mask[8] = 1.0

    cur_s = skills_cpu.exec_skill
    obs[106] = float(cur_s + 1) / float(N_SKILLS)
    obs[107] = min(1.0, max(0.0, float(skills_cpu.exec_meta[4])))
    obs[108] = min(1.0, max(0.0, float(skills_cpu.exec_meta[5])))
    obs[109] = min(2.0, max(0.0, (now - float(skills_cpu.exec_meta[0])) / 8.0))
    if 0 <= cur_s < N_SKILLS:
        obs[110 + cur_s] = 1.0
    return obs, mask
