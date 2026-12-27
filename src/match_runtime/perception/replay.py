"""Synthetic raw stereo source and evaluator, separate from sensor inference.

The historical 14-piece contact fixture is a controlled push, not a game.
The caller supplies post-transport field velocity targets. Only frames(), rig
and odometry enter perception. Never pass truth(), score() or goals() to it.
"""
from math import hypot, isfinite

import numpy as np


class Replay:
    """Fixed 294 mm square, 5 ms MuJoCo contact, exact simulated odometry."""

    def __init__(self, layout="center", team="red", *, pursuit=False):
        from rival_vision.contact_view_scene import ContactScene
        if team not in ("red","white"):
            raise ValueError("team")
        self.team = team
        self._sign = 1 if team=="red" else -1
        self._world = ContactScene(layout)
        self.pursuit = pursuit
        if pursuit:
            # The standard fixture lets the front target leave range. Also
            # exercise the archived plate templates with a following car. The
            # law and wheel budget are identical for the two competing arms.
            self._world.rival = lambda t: self._world.motion.data.qpos[2:4]*1000.
        self.rig = self._world.rig
        self.time_ns = 0
        self.pose = (*self._world.origin,0. if team=="red" else 180.)

    def _field(self, xy):
        x,y = map(float,xy)
        return (x,y) if self._sign==1 else (3000.-x,2000.-y)

    def step(self, velocity_m_s, dt_ms=150):
        """Use ContactMotion's drive and floor model, allowing goal-wall contacts."""
        from rival_vision.contact_view_scene import MU, sim
        vx,vy = map(float,velocity_m_s)
        if (not all(map(isfinite,(vx,vy))) or hypot(vx,vy)>.300001 or
                type(dt_ms) is not int or dt_ms<=0 or dt_ms%5):
            raise ValueError("expected <=0.30 m/s and a positive multiple of 5 ms")
        motion = self._world.motion
        m,d = motion.model,motion.data
        target = self._sign*np.array([vx,vy])
        for _ in range(dt_ms//5):
            if self.pursuit:
                # Follow the start separation, never advance into a stationary
                # plate. Retain the original Y drift (0.067 m/s).
                gap = d.qpos[2]-d.qpos[0]
                d.qvel[2] = np.clip((.826-gap)/.15,-.23,0.)
            sim.apply_floor(m,d,MU)
            err = target-d.qvel[:2]
            d.qfrc_applied[:2] = m.body_mass[1]*err*min(1/.035,1.8/max(np.linalg.norm(err),1e-8))
            sim.mj.mj_step(m,d)
        self.time_ns += dt_ms*1_000_000
        motion.xy = (d.qpos[:2]*1000).tolist()
        self.pose = (*self._field(motion.xy),self.pose[2])
        return self.pose

    def frames(self, own_mm, exposure_ns):
        """Render only the current instant. Neither warping to later poses nor replay labels."""
        if exposure_ns!=self.time_ns or tuple(own_mm[:2])!=self.pose[:2]:
            raise ValueError("render at the actual exposure pose and time")
        motion = self._world.motion
        t = self.time_ns/1e9
        self._world.boundary(motion.xy,t)
        if not self.pursuit:
            return self._world.draw(motion.snapshot(self.time_ns//1_000_000),t)
        disks = motion.data.qpos[4:].reshape(32,3)[:len(self._world.labels)]
        state = dict(own_mm=motion.xy, rival_mm=self._world.rival(t),
                     xy_mm=disks[:,:2]*1000.,yaw_rad=disks[:,2].tolist())
        return self._world.draw(state,t)

    def truth(self):
        """Evaluation only. Positions refer to the current physical state."""
        d = self._world.motion.data
        points = d.qpos[4:].reshape(32,3)[:len(self._world.labels),:2]*1000.
        pieces = []
        for pos,label in zip(points,self._world.labels,strict=True):
            team,kind = label.split("_")
            x,y = self._field(pos)
            pieces.append(dict(x=x,y=y,team=team,kind=kind))
        return dict(time_ns=self.time_ns,pieces=pieces,opponent_xy=self._field(d.qpos[2:4]*1000))

    def _legal(self):
        from strategy_v2.portable.belief import _in_goal_cpu
        # The planar fixture constrains every disk to the floor. Own colour
        # and a complete 67 mm footprint are required; opponents count zero.
        return [p for p in self.truth()["pieces"] if p["team"]==self.team and
                _in_goal_cpu(p["x"],p["y"],int(self.team=="white"))]

    def goals(self):
        return len(self._legal())

    def score(self):
        """Instantaneous regular points; final scoring still requires a settled field."""
        from vision.detect import VALUES
        return sum(VALUES[p["kind"]] for p in self._legal())
