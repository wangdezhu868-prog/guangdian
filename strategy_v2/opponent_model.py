"""Within-episode online Bayesian opponent archetype modeling with change-point
forgetting (inspired by Deep BPR+, Zheng et al. NeurIPS 2018).

Tracks 6 behavioral archetypes purely from local robot observations (2D LiDAR
opponent trajectory & velocity + local goal belief changes), with exact GPU Warp
and CPU NumPy parity.
"""
import numpy as np
import warp as wp
from strategy_v2.portable.opponent_model import ARCHETYPES, N_ARCHETYPES, OpponentModelCPU


@wp.kernel(enable_backward=False)
def _update_opponent_kernel(
    cars_v2: wp.array3d(dtype=float),
    summary: wp.array3d(dtype=float),
    active: wp.array(dtype=int),
    dt_control: float,
    posterior: wp.array3d(dtype=float),     # [W, 2, 6]
    kinematics: wp.array3d(dtype=float),    # [W, 2, 8]: filt_x, filt_y, filt_vx, filt_vy,
                                            #            age_unseen, prev_own_g, prev_opp_g, switch_alert
    long_avg: wp.array3d(dtype=float),      # [W, 2, 6] slow EMA posterior for change-point detection
):
    w, side = wp.tid()
    if active[w] == 0:
        return
    own = wp.vec2(cars_v2[w, side, 0], cars_v2[w, side, 1])
    opp_seen = cars_v2[w, side, 6] > 0.5
    home = wp.vec2(200.0 + float(side) * 2600.0, 1000.0)
    away = wp.vec2(2800.0 - float(side) * 2600.0, 1000.0)

    own_g = summary[w, side, 0]
    opp_g = summary[w, side, 1]
    d_own_g = own_g - kinematics[w, side, 5]
    d_opp_g = opp_g - kinematics[w, side, 6]
    kinematics[w, side, 5] = own_g
    kinematics[w, side, 6] = opp_g

    if not opp_seen:
        kinematics[w, side, 4] += dt_control
        # Mild drift toward uniform when opponent is unobserved.
        for k in range(6):
            posterior[w, side, k] = 0.992 * posterior[w, side, k] + 0.008 * (1.0 / 6.0)
        kinematics[w, side, 7] *= 0.95
        return

    ox = cars_v2[w, side, 2]
    oy = cars_v2[w, side, 3]
    ovx = cars_v2[w, side, 4]
    ovy = cars_v2[w, side, 5]
    if kinematics[w, side, 4] > 1.5 or kinematics[w, side, 0] < 0.0:
        fx, fy, fvx, fvy = ox, oy, ovx, ovy
    else:
        fx = 0.65 * ox + 0.35 * kinematics[w, side, 0]
        fy = 0.65 * oy + 0.35 * kinematics[w, side, 1]
        fvx = 0.55 * ovx + 0.45 * kinematics[w, side, 2]
        fvy = 0.55 * ovy + 0.45 * kinematics[w, side, 3]
    kinematics[w, side, 0] = fx
    kinematics[w, side, 1] = fy
    kinematics[w, side, 2] = fvx
    kinematics[w, side, 3] = fvy
    kinematics[w, side, 4] = 0.0

    pos = wp.vec2(fx, fy)
    vel = wp.vec2(fvx, fvy)
    spd = wp.length(vel)
    d_home = wp.length(pos - home)
    d_away = wp.length(pos - away)
    d_me = wp.length(pos - own)
    dist_long_wall = wp.min(fy, 2000.0 - fy)

    # Signed radial speeds toward home goal, away goal, and our car.
    v_to_home = wp.dot(vel, (home - pos) / wp.max(1.0, d_home))
    v_to_away = wp.dot(vel, (away - pos) / wp.max(1.0, d_away))
    v_to_me = wp.dot(vel, (own - pos) / wp.max(1.0, d_me))
    v_to_wall = wp.where(fy < 1000.0, -fvy, fvy)

    # Compute unnormalized soft likelihoods L(obs | archetype) >= 0.15.
    # 0: rusher — pushes along midfield -> away goal band, scores into away goal.
    in_corr = wp.where(wp.abs(fy - 1000.0) < 420.0, 1.0, 0.0)
    l0 = 0.35 + 0.85 * in_corr * wp.where(d_away < 1500.0, 1.0, 0.0)
    l0 += wp.where(v_to_away > 180.0, 0.75, 0.0) + wp.where(d_opp_g > 0.8, 1.4, 0.0)
    l0 -= wp.where(d_home < 1000.0, 0.25, 0.0)

    # 1: raider_poacher — crosses into our half, heads for our goal or clears our points.
    l1 = 0.25 + wp.where(d_home < 1250.0, 1.15, 0.0) + wp.where(d_home < 750.0, 1.05, 0.0)
    l1 += wp.where(v_to_home > 180.0, 0.85, 0.0) + wp.where(d_own_g < -0.8, 1.8, 0.0)

    # 2: exile_sweeper — operates near north/south long walls or pushes strongly toward them.
    l2 = 0.25 + wp.where(dist_long_wall < 450.0, 1.15, 0.0) + wp.where(dist_long_wall < 260.0, 0.90, 0.0)
    l2 += wp.where(v_to_wall > 220.0 and dist_long_wall < 750.0, 0.85, 0.0)

    # 3: interceptor — hovers midfield and closes onto our car's zone.
    in_mid = wp.where(wp.abs(fx - 1500.0) < 550.0 and wp.abs(fy - 1000.0) < 500.0, 1.0, 0.0)
    l3 = 0.30 + 0.75 * in_mid + wp.where(d_me < 750.0, 0.75, 0.0) + wp.where(v_to_me > 180.0, 0.65, 0.0)

    # 4: guard_camper — low-speed shadow/camping near enemy goal front.
    l4 = 0.25 + wp.where(d_away < 750.0 and spd < 220.0, 1.55, 0.0) + wp.where(d_away < 600.0 and opp_g > 0.5, 0.75, 0.0)

    # 5: adaptive_switcher — boosted when short-term behavior diverges from slow EMA.
    div = float(0.0)
    for k in range(5):
        div += wp.abs(posterior[w, side, k] - long_avg[w, side, k])
    sw_alert = 0.88 * kinematics[w, side, 7] + 0.12 * wp.clamp(div * 1.4, 0.0, 1.0)
    kinematics[w, side, 7] = sw_alert
    l5 = 0.42 + 1.35 * sw_alert

    # HMM forgetting transition + tempered Bayes update (alpha = 0.30).
    eta = float(0.04)
    alpha = float(0.30)
    p0 = ((1.0 - eta) * posterior[w, side, 0] + eta / 6.0) * wp.pow(wp.max(0.15, l0), alpha)
    p1 = ((1.0 - eta) * posterior[w, side, 1] + eta / 6.0) * wp.pow(wp.max(0.15, l1), alpha)
    p2 = ((1.0 - eta) * posterior[w, side, 2] + eta / 6.0) * wp.pow(wp.max(0.15, l2), alpha)
    p3 = ((1.0 - eta) * posterior[w, side, 3] + eta / 6.0) * wp.pow(wp.max(0.15, l3), alpha)
    p4 = ((1.0 - eta) * posterior[w, side, 4] + eta / 6.0) * wp.pow(wp.max(0.15, l4), alpha)
    p5 = ((1.0 - eta) * posterior[w, side, 5] + eta / 6.0) * wp.pow(wp.max(0.15, l5), alpha)
    z = wp.max(1.0e-8, p0 + p1 + p2 + p3 + p4 + p5)

    posterior[w, side, 0] = p0 / z
    posterior[w, side, 1] = p1 / z
    posterior[w, side, 2] = p2 / z
    posterior[w, side, 3] = p3 / z
    posterior[w, side, 4] = p4 / z
    posterior[w, side, 5] = p5 / z

    for k in range(6):
        long_avg[w, side, k] = 0.96 * long_avg[w, side, k] + 0.04 * posterior[w, side, k]


class OpponentModelGPU:
    """Batched CUDA online Bayesian opponent archetype tracker."""

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.n = int(nworld)
        self.posterior = wp.full((self.n, 2, N_ARCHETYPES), 1.0 / N_ARCHETYPES, dtype=float, device=self.dev)
        self.kinematics = wp.zeros((self.n, 2, 8), dtype=float, device=self.dev)
        self.long_avg = wp.full((self.n, 2, N_ARCHETYPES), 1.0 / N_ARCHETYPES, dtype=float, device=self.dev)
        self.reset()

    def reset(self):
        self.posterior.fill_(1.0 / N_ARCHETYPES)
        self.long_avg.fill_(1.0 / N_ARCHETYPES)
        self.kinematics.zero_()
        kinit = np.zeros((self.n, 2, 8), dtype=np.float32)
        kinit[..., 0] = -1.0
        kinit[..., 1] = -1.0
        kinit[..., 4] = 99.0
        self.kinematics.assign(kinit)

    def update(self, cars_v2, summary, active, dt_control: float = 0.15):
        wp.launch(
            _update_opponent_kernel,
            (self.n, 2),
            [cars_v2, summary, active, float(dt_control), self.posterior, self.kinematics, self.long_avg],
            device=self.dev,
        )
        return self.posterior, self.kinematics
