"""Within-episode online Bayesian opponent archetype modeling with change-point
forgetting (inspired by Deep BPR+, Zheng et al. NeurIPS 2018).

Tracks 6 behavioral archetypes purely from local robot observations (2D LiDAR
opponent trajectory & velocity + local goal belief changes), with exact GPU Warp
and CPU NumPy parity.
"""
import math
import numpy as np


ARCHETYPES = (
    "rusher",            # 0: drives pieces straight into opponent's own goal
    "raider_poacher",    # 1: invades our half / raids our goal to clear points
    "exile_sweeper",     # 2: sweeps strips toward north/south long walls
    "interceptor",       # 3: contests midfield / mirrors our car's position
    "guard_camper",      # 4: camps / shadows near enemy goal defense corridor
    "adaptive_switcher", # 5: rapidly switches behavioral modes mid-match
)
N_ARCHETYPES = len(ARCHETYPES)


class OpponentModelCPU:
    """Exact single-robot NumPy mirror of OpponentModelGPU for zero-CUDA deployment."""

    def __init__(self, team: int):
        self.side = int(team)
        self.posterior = np.full(N_ARCHETYPES, 1.0 / N_ARCHETYPES, dtype=np.float32)
        self.long_avg = np.full(N_ARCHETYPES, 1.0 / N_ARCHETYPES, dtype=np.float32)
        self.kinematics = np.zeros(8, dtype=np.float32)
        self.reset()

    def reset(self):
        self.posterior.fill(1.0 / N_ARCHETYPES)
        self.long_avg.fill(1.0 / N_ARCHETYPES)
        self.kinematics.fill(0.0)
        self.kinematics[0] = -1.0
        self.kinematics[1] = -1.0
        self.kinematics[4] = 99.0

    def update(self, car_v2: np.ndarray, summary: np.ndarray, dt_control: float = 0.15):
        side = self.side
        own_x, own_y = float(car_v2[0]), float(car_v2[1])
        opp_seen = float(car_v2[6]) > 0.5
        home_x, home_y = 200.0 + float(side) * 2600.0, 1000.0
        away_x, away_y = 2800.0 - float(side) * 2600.0, 1000.0

        own_g, opp_g = float(summary[0]), float(summary[1])
        d_own_g = own_g - float(self.kinematics[5])
        d_opp_g = opp_g - float(self.kinematics[6])
        self.kinematics[5] = own_g
        self.kinematics[6] = opp_g

        if not opp_seen:
            self.kinematics[4] += dt_control
            self.posterior[:] = 0.992 * self.posterior + 0.008 * (1.0 / 6.0)
            self.kinematics[7] *= 0.95
            return self.posterior, self.kinematics

        ox, oy = float(car_v2[2]), float(car_v2[3])
        ovx, ovy = float(car_v2[4]), float(car_v2[5])
        if self.kinematics[4] > 1.5 or self.kinematics[0] < 0.0:
            fx, fy, fvx, fvy = ox, oy, ovx, ovy
        else:
            fx = 0.65 * ox + 0.35 * float(self.kinematics[0])
            fy = 0.65 * oy + 0.35 * float(self.kinematics[1])
            fvx = 0.55 * ovx + 0.45 * float(self.kinematics[2])
            fvy = 0.55 * ovy + 0.45 * float(self.kinematics[3])
        self.kinematics[0:5] = (fx, fy, fvx, fvy, 0.0)

        spd = math.hypot(fvx, fvy)
        d_home = math.hypot(fx - home_x, fy - home_y)
        d_away = math.hypot(fx - away_x, fy - away_y)
        d_me = math.hypot(fx - own_x, fy - own_y)
        dist_long = min(fy, 2000.0 - fy)

        v_to_home = (fvx * (home_x - fx) + fvy * (home_y - fy)) / max(1.0, d_home)
        v_to_away = (fvx * (away_x - fx) + fvy * (away_y - fy)) / max(1.0, d_away)
        v_to_me = (fvx * (own_x - fx) + fvy * (own_y - fy)) / max(1.0, d_me)
        v_to_wall = -fvy if fy < 1000.0 else fvy

        in_corr = 1.0 if abs(fy - 1000.0) < 420.0 else 0.0
        l0 = 0.35 + 0.85 * in_corr * (1.0 if d_away < 1500.0 else 0.0)
        l0 += (0.75 if v_to_away > 180.0 else 0.0) + (1.4 if d_opp_g > 0.8 else 0.0)
        l0 -= 0.25 if d_home < 1000.0 else 0.0

        l1 = 0.25 + (1.15 if d_home < 1250.0 else 0.0) + (1.05 if d_home < 750.0 else 0.0)
        l1 += (0.85 if v_to_home > 180.0 else 0.0) + (1.8 if d_own_g < -0.8 else 0.0)

        l2 = 0.25 + (1.15 if dist_long < 450.0 else 0.0) + (0.90 if dist_long < 260.0 else 0.0)
        l2 += 0.85 if (v_to_wall > 220.0 and dist_long < 750.0) else 0.0

        in_mid = 1.0 if (abs(fx - 1500.0) < 550.0 and abs(fy - 1000.0) < 500.0) else 0.0
        l3 = 0.30 + 0.75 * in_mid + (0.75 if d_me < 750.0 else 0.0) + (0.65 if v_to_me > 180.0 else 0.0)

        l4 = 0.25 + (1.55 if (d_away < 750.0 and spd < 220.0) else 0.0) + (0.75 if (d_away < 600.0 and opp_g > 0.5) else 0.0)

        div = float(np.abs(self.posterior[:5] - self.long_avg[:5]).sum())
        sw_alert = 0.88 * float(self.kinematics[7]) + 0.12 * min(1.0, max(0.0, div * 1.4))
        self.kinematics[7] = sw_alert
        l5 = 0.42 + 1.35 * sw_alert

        eta, alpha = 0.04, 0.30
        likes = np.array([l0, l1, l2, l3, l4, l5], dtype=np.float32)
        pred = (1.0 - eta) * self.posterior + eta / 6.0
        unnorm = pred * np.power(np.maximum(0.15, likes), alpha)
        self.posterior[:] = unnorm / max(1e-8, float(unnorm.sum()))
        self.long_avg[:] = 0.96 * self.long_avg + 0.04 * self.posterior
        return self.posterior, self.kinematics
