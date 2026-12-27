"""Team-symmetric, permutation-invariant 122-dim observation builder (GPU Warp + CPU NumPy).

Strictly uses only local robot observations, persistent belief summary, 2D LiDAR
opponent kinematics/posterior, and per-skill geometric affordances. Never reads
ground-truth physics state or opponent private observations.
"""
import warp as wp

from strategy_v2.opponent_model import N_ARCHETYPES
from strategy_v2.skills import AFF_DIM, N_SKILLS, WAYPOINTS
from strategy_v2.portable.obs_builder import OBS_DIM, build_obs_cpu


@wp.kernel(enable_backward=False)
def _build_obs_kernel(
    cars_v2: wp.array3d(dtype=float),
    summary: wp.array3d(dtype=float),
    opp_post: wp.array3d(dtype=float),
    opp_kin: wp.array3d(dtype=float),
    best_aff: wp.array4d(dtype=float),
    exec_skill: wp.array2d(dtype=int),
    exec_meta: wp.array3d(dtype=float),
    ticks: wp.array(dtype=int),
    golden: int,
    obs_out: wp.array3d(dtype=float),   # [W, 2, 122]
    mask_out: wp.array3d(dtype=float),  # [W, 2, 12] 1.0 if feasible else 0.0
):
    w, side = wp.tid()
    now = float(ticks[w]) * 0.005
    limit_s = wp.where(golden != 0, 60.0, 120.0)
    mx = cars_v2[w, side, 0]
    my = cars_v2[w, side, 1]
    away_x = 2800.0 - float(side) * 2600.0
    fwd_sign = wp.where(side == 0, 1.0, -1.0)  # +1 points from own goal toward enemy goal

    # [0..9]: global belief & clock features
    obs_out[w, side, 0] = wp.clamp(now / limit_s, 0.0, 1.0)
    obs_out[w, side, 1] = wp.clamp((limit_s - now) / limit_s, 0.0, 1.0)
    obs_out[w, side, 2] = float(golden)
    obs_out[w, side, 3] = wp.clamp(summary[w, side, 0] / 15.0, 0.0, 3.0)
    obs_out[w, side, 4] = wp.clamp(summary[w, side, 1] / 15.0, 0.0, 3.0)
    obs_out[w, side, 5] = wp.clamp(summary[w, side, 2] / 15.0, -3.0, 3.0)
    obs_out[w, side, 6] = wp.clamp(summary[w, side, 3] / 16.0, 0.0, 2.0)
    obs_out[w, side, 7] = wp.clamp(summary[w, side, 4] / 32.0, 0.0, 1.0)
    obs_out[w, side, 8] = wp.clamp(summary[w, side, 5], 0.0, 1.0)
    obs_out[w, side, 9] = wp.clamp(summary[w, side, 6] / 16.0, 0.0, 2.0)

    # [10..15]: self-centric pose & goal freshness
    own_x_norm = wp.where(side == 0, mx / 3000.0, 1.0 - mx / 3000.0)
    obs_out[w, side, 10] = wp.clamp(own_x_norm, 0.0, 1.0)
    obs_out[w, side, 11] = wp.clamp((my - 1000.0) / 1000.0, -1.0, 1.0)
    obs_out[w, side, 12] = wp.clamp(summary[w, side, 7] / 20.0, 0.0, 2.0)
    obs_out[w, side, 13] = wp.clamp(summary[w, side, 8] / 20.0, 0.0, 2.0)
    obs_out[w, side, 14] = wp.clamp(summary[w, side, 9] / 10.0, 0.0, 2.0)
    obs_out[w, side, 15] = wp.clamp(wp.length(wp.vec2(mx - away_x, my - 1000.0)) / 3000.0, 0.0, 1.5)

    # [16..21]: 6 VOI active perception hotspots
    for k in range(6):
        obs_out[w, side, 16 + k] = wp.clamp(summary[w, side, 10 + k] / 3.0, 0.0, 1.0)

    # [22..33]: LiDAR opponent kinematics (team-mirrored) + 6-dim Bayesian posterior
    opp_valid = opp_kin[w, side, 0] >= 0.0 and opp_kin[w, side, 4] < 1.8
    obs_out[w, side, 22] = wp.where(opp_valid, 1.0, 0.0)
    if opp_valid:
        ox = opp_kin[w, side, 0]
        oy = opp_kin[w, side, 1]
        ovx = opp_kin[w, side, 2]
        ovy = opp_kin[w, side, 3]
        obs_out[w, side, 23] = wp.clamp(fwd_sign * (ox - mx) / 3000.0, -1.0, 1.0)
        obs_out[w, side, 24] = wp.clamp((oy - my) / 2000.0, -1.0, 1.0)
        obs_out[w, side, 25] = wp.clamp(fwd_sign * ovx / 650.0, -1.5, 1.5)
        obs_out[w, side, 26] = wp.clamp(ovy / 650.0, -1.5, 1.5)
    else:
        obs_out[w, side, 23] = 0.0
        obs_out[w, side, 24] = 0.0
        obs_out[w, side, 25] = 0.0
        obs_out[w, side, 26] = 0.0
    obs_out[w, side, 27] = wp.clamp(opp_kin[w, side, 7], 0.0, 1.0)
    for a in range(N_ARCHETYPES):
        obs_out[w, side, 28 + a] = opp_post[w, side, a]

    # [34..105]: 12 x 6 skill affordances + feasibility mask
    any_feas = float(0.0)
    for s in range(N_SKILLS):
        base = 34 + s * AFF_DIM
        feas = wp.where(best_aff[w, side, s, 0] > 0.5, 1.0, 0.0)
        any_feas = wp.max(any_feas, feas)
        mask_out[w, side, s] = feas
        obs_out[w, side, base + 0] = feas
        obs_out[w, side, base + 1] = wp.clamp(best_aff[w, side, s, 1] / 10.0, -2.0, 2.0) * feas
        obs_out[w, side, base + 2] = wp.clamp(best_aff[w, side, s, 2] / 8.0, 0.0, 2.0) * feas
        obs_out[w, side, base + 3] = wp.clamp(best_aff[w, side, s, 3] / 3.0, 0.0, 2.0) * feas
        obs_out[w, side, base + 4] = wp.clamp(best_aff[w, side, s, 4] / 10.0, 0.0, 2.0) * feas
        obs_out[w, side, base + 5] = wp.clamp(best_aff[w, side, s, 5], 0.0, 1.0) * feas
    if any_feas < 0.5:
        mask_out[w, side, 8] = 1.0  # guarantee valid categorical distribution (active_recon fallback)

    # [106..109]: current option execution state
    cur_s = exec_skill[w, side]
    obs_out[w, side, 106] = float(cur_s + 1) / float(N_SKILLS)
    obs_out[w, side, 107] = wp.clamp(exec_meta[w, side, 4], 0.0, 1.0)
    obs_out[w, side, 108] = wp.clamp(exec_meta[w, side, 5], 0.0, 1.0)
    obs_out[w, side, 109] = wp.clamp((now - exec_meta[w, side, 0]) / 8.0, 0.0, 2.0)

    # [110..121]: current active skill one-hot
    for s in range(N_SKILLS):
        obs_out[w, side, 110 + s] = wp.where(cur_s == s, 1.0, 0.0)


def build_obs_gpu(cars_v2, summary, opp_post, opp_kin, skills_gpu, ticks, golden: bool, obs_out, mask_out):
    wp.launch(
        _build_obs_kernel,
        (skills_gpu.n, 2),
        [
            cars_v2, summary, opp_post, opp_kin, skills_gpu.best_aff,
            skills_gpu.exec_skill, skills_gpu.exec_meta, ticks, int(golden),
            obs_out, mask_out,
        ],
        device=skills_gpu.dev,
    )
    return obs_out, mask_out
