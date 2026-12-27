"""Optional velocity initialization after independent, gated camera exposures.

Uses hardware_v3.rival.tracker.RivalTracker unchanged. Its documented sources
include the SORT constant-velocity model, Deep SORT Mahalanobis association,
Stone Soup covariance intersection and FilterPy's Joseph update:
https://github.com/nwojke/deep_sort/blob/master/deep_sort/kalman_filter.py
https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/kalman_filter.py
The two-point covariance below is the linear propagation for this tracker's
specific [x, y, vx, vy] order and piecewise-constant acceleration model.
The 1000 mm/s prior is an experimental sensitivity setting.
"""
from dataclasses import replace

import numpy as np

from hardware_v3.rival.tracker import RivalTracker


WIDE_SIGMA = 1000.  # mm/s per axis, twice the native initial standard deviation


def _two_point(z1, R1, z2, R2, dt, sigma_accel):
    """State at exposure 2, assuming independent measurement errors across times.

    v2 = (p2-p1)/dt + a*dt/2 under the same acceleration model as _predict.
    Error = [e2, (e2-e1)/dt - a*dt/2]. Both estimates use the latest
    measurement, hence the positive position/velocity covariance. Each R is
    the full fused 2-D covariance, including its off-diagonal terms. Shared
    systematic errors across exposures are unmodelled, as in RivalTracker.
    """
    x = np.r_[z2, (z2-z1)/dt]
    cross = R2/dt
    velocity = (R1+R2)/(dt*dt) + np.eye(2)*(sigma_accel*dt/2.)**2
    P = np.block([[R2, cross], [cross.T, velocity]])
    return x, (P+P.T)*.5


class _TwoPoint(RivalTracker):
    def _joint(self, candidates):
        joint = super()._joint(candidates)
        if self.hits == 1 and joint is not None:
            # This is after native association and cross-view skew compensation,
            # but still before correction. Save nothing across update() calls.
            self._confirmation = (self.last, self.x[:2].copy(), self.P[:2,:2].copy(), joint)
        return joint

    def update(self, detections, pose_at, now):
        self._confirmation = None
        try:
            fix = super().update(detections, pose_at, now)
            if fix is None or self.hits != 2:
                return fix
            t1, z1, R1, (t2, z2, R2) = self._confirmation
            # Only a native acceptance can get here. Replace the native second
            # posterior in full. Never correct the two-point seed with z2 again.
            self.x, self.P = _two_point(z1,R1,z2,R2,t2-t1,self.sigma_accel)
            return replace(fix, xy=tuple(map(float,self.x[:2])),
                           velocity=tuple(map(float,self.x[2:])),
                           sigma_mm=tuple(np.sqrt(np.diag(self.P)[:2]).tolist()))
        finally:
            self._confirmation = None


class _Wide(RivalTracker):
    """Change the velocity gain on confirmation without admitting extra candidates."""

    def reset(self):
        super().reset()
        self._association_prior = None

    def _collect(self, detections, pose_at, now):
        if self.hits != 1:
            return super()._collect(detections, pose_at, now)
        # A larger prior also widens the innovation gate. Hold the original
        # association covariance for hit 2 so this comparison isolates the gain.
        prior, self.P = self.P, self._association_prior
        try:
            return super()._collect(detections, pose_at, now)
        finally:
            self.P = prior

    def update(self, detections, pose_at, now):
        previous = self.last
        fix = super().update(detections, pose_at, now)
        if self.hits == 1 and previous != self.last:
            # Includes first association in the same call that timed out an old track.
            self._association_prior = self.P.copy()
            self.P[2:,2:] = np.eye(2)*WIDE_SIGMA**2
        elif self.hits != 1:
            self._association_prior = None
        return fix


def make(kind, planes, centers, threshold=.45):
    """Return a fresh camera tracker with the live pipeline's acceleration setting.

    All modes use the native confirmation gate and time rules. From the third
    exposure on, different estimates can change later associations under the
    same fixed gate. No extra hit, prediction-only output or velocity clamp.
    """
    classes = {"native":RivalTracker, "wide":_Wide, "two":_TwoPoint}
    if not isinstance(kind,str) or kind not in classes:
        raise ValueError("unknown velocity initialization")
    return classes[kind](planes,centers=centers,min_score=threshold,sigma_accel=4500.)
