"""CPU MuJoCo world and synthetic pixel producer for a single isolated push."""
import math

import cv2
import numpy as np

from hardware_v3.coast import short_play as sim
from hardware_v3.contact_fit.width import MU
from hardware_v3.stop.log import check
from . import moving_clock, near_eval
from .moving_view import ORIGIN
from .moving_view_scene import Scene
from .policy_trace import override
from .scenes import scene


COUNT = 14
RIVAL_V = (-40., 10./.15)


class ContactMotion(moving_clock.ClockMotion):
    """Use the original heartbeats and GMR sampler. Only MuJoCo supplies odometry."""
    def __init__(self, limit, *, pieces):
        super().__init__(limit, "ready")
        self.model = m = sim.field()
        self.data = d = sim.mj.MjData(m)
        check(len(pieces) == COUNT and tuple(self.xy) == ORIGIN and sim.DT == .005,
              "wrong board or step")
        d.qpos[:4] = np.array([*ORIGIN, *Scene.rival(0.)]) / 1000
        d.qvel[2:4] = np.array(RIVAL_V) / 1000
        pos = d.qpos[4:].reshape(32, 3)
        pos[:COUNT, :2] = np.array(pieces) / 1000
        # The original model has 32 disks. Park the unused ones beyond the east wall.
        pos[COUNT:, 0] = 4. + np.arange(32-COUNT)*.10
        pos[COUNT:, 1] = 1.
        sim.mj.mj_forward(m, d)
        check(not d.ncon, "overlapping initial state")
        self.history = []
        self.contacts = []

    def snapshot(self, ms):
        d = self.data
        discs = d.qpos[4:].reshape(32, 3)[:COUNT]
        opponent = d.qpos[2:4]*1000
        check(np.allclose(opponent, Scene.rival(ms/1000), atol=1e-6, rtol=0)
              and np.isfinite(discs).all(), "invalid scene dynamics")
        return dict(ms=ms, own_mm=self.xy.copy(), rival_mm=opponent.tolist(),
                    xy_mm=(discs[:, :2]*1000).tolist(), yaw_rad=discs[:, 2].tolist())

    def substep(self, target, ms):
        m, d = self.model, self.data
        sim.apply_floor(m, d, MU)
        # Same force-limited XY drive as hardware_v3.coast.short_play.trial.
        err = target-d.qvel[:2]
        d.qfrc_applied[:2] = m.body_mass[1]*err*min(1/.035, 1.8/max(np.linalg.norm(err), 1e-8))
        sim.mj.mj_step(m, d)
        # Euler's contact array is for the configuration *entering* this 5 ms step.
        plate, pairs = [], []
        if d.ncon:
            for a, b in m.geom_bodyid[d.contact.geom]:
                a, b = sorted((int(a), int(b)))
                check(a >= 1 and a != 2 and 3 <= b < 3+COUNT,
                      "outside isolated push fixture")
                if a == 1:
                    plate.append(b-3)
                else:
                    pairs.append([a-3, b-3])
            self.contacts.append(dict(ms=ms, plate=sorted(plate), pairs=sorted(pairs)))

    def advance(self, cmd, tick, n=15):
        check(n == 15, "full intervals only")
        packet, _ = super().advance(cmd, tick, n)
        # Discard the free-running integral returned by ClockMotion. The next
        # decision and both cameras use exclusively the new MuJoCo state.
        self.xy = packet["odom_mm"].copy()
        positions = []
        for i, v in enumerate(packet["field_targets_mm_s"]):
            ms = tick*150+i*10
            target = np.asarray(v)/1000
            self.substep(target, ms)
            self.substep(target, ms+5)
            self.xy = (self.data.qpos[:2]*1000).tolist()
            positions.append(self.xy)
            if i in (4, 14):
                self.history.append(self.snapshot(ms+10))
        packet["end_mm"] = self.xy.copy()
        return packet, positions


LAYOUTS = ("center", "upper", "lower", "stagger", "near")
PROBES = ("blind_left", "blind_right", "spread", "side")
CHECK = ("partial", "close", "gaps", "wide")


def arrange(pieces, layout):
    """Stress the tracker without changing cameras, on-board code or contact parameters."""
    check(layout in LAYOUTS+PROBES+CHECK, "unknown layout")
    if layout in CHECK:
        # Off-axis pushes and intermediate gaps kept apart from the earlier runs.
        dx,dy,gap = {"partial":(50,25,12), "close":(85,-20,18),
                     "gaps":(-22,-20,18), "wide":(-30,105,12)}[layout]
        return [[x+dx-gap*(i//5), y+dy] for i,(x,y) in enumerate(pieces)]
    if layout in ("blind_left", "blind_right"):
        dy = 35 if layout == "blind_left" else -35
        return [[x+95, y+dy] for x,y in (pieces if dy > 0 else reversed(pieces))]
    if layout == "spread":
        return [[x-12-45*(i//5), y] for i,(x,y) in enumerate(pieces)]
    if layout == "side":
        return [[x, y+70] for x,y in reversed(pieces)]
    if layout == "center":
        return pieces
    if layout in ("upper","lower"):
        # Same lateral offset and pitch, opposite direction and label order.
        dy = 90 if layout == "upper" else -90
        return [[x-45, y+dy] for x,y in (pieces if dy > 0 else reversed(pieces))]
    if layout == "near":
        # Front rank partially outside the calibrated region on the first exposure.
        return [[x+70, y] for x,y in pieces]
    # Three columns with gaps instead of an immediate chain of collisions.
    return [[x - 28*(i//5), y + (35,-35,0)[i//5]] for i,(x,y) in enumerate(pieces)]


class ContactScene(Scene):
    """Preserve the original chess-top pixels. Translate and rotate each disk separately."""
    def __init__(self, layout="center"):
        render = near_eval.render
        def labels(*args):
            entries, images = render(*args)
            self.labels = [a["label"] for a in entries]
            return entries, images
        with override(near_eval, "render", labels):
            super().__init__()
        self.texture_points = self.pieces
        self.pieces = arrange(self.texture_points, layout)
        self.motion = ContactMotion(.30, pieces=self.pieces)
        self.layers = []
        a = np.linspace(0., 2*math.pi, 96, endpoint=False)
        circle = np.stack([np.cos(a), np.sin(a)], axis=1)*33.5
        all_masks = np.zeros_like(self.mask)
        for point in self.texture_points:
            src = np.asarray(point)-self.origin
            polygon = (circle+src)[None]
            uv = cv2.perspectiveTransform(polygon, self.projection["rear"])[0]
            mask = np.zeros_like(self.mask)
            cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 255)
            all_masks |= mask
            self.layers.append((src, mask))
        # Once a disk has moved, its old glyph must not remain on the floor.
        holes = cv2.dilate(all_masks, np.ones((5, 5), np.uint8))
        self.empty = cv2.inpaint(self.texture, holes, 3., cv2.INPAINT_TELEA)

    def factory(self, limit):
        check(limit == self.motion.limit and not self.motion.history, "single-use scene only")
        return self.motion

    def boundary(self, xy, t_s):
        x, y = xy
        rx, ry = self.rival(t_s)
        check(147. < x < 2853. and 147. < y < 1853. and
              165. < rx-x-self.centers["front"][0] < 2640. and
              max(abs(rx-x), abs(ry-y)) > 147.+150.*(math.cos(.13)+math.sin(.13)),
              "unsupported camera or car contact")
        return None

    def frames(self, xy, t_s):
        state = self.motion.history[-2]
        check(state["ms"] == round(t_s*1000) and state["own_mm"] == xy,
              "wrong exposure pose")
        return self.draw(state, t_s)

    def draw(self, state, t_s):
        xy = state["own_mm"]
        if (np.allclose(state["xy_mm"], self.texture_points, rtol=0., atol=1e-8) and
                not any(state["yaw_rad"])):
            return super().frames(xy, t_s)
        rx, ry = state["rival_mm"]
        x, y = xy
        fx, fy, _ = self.centers["front"]
        front, _ = scene(726161, target=True, pose=(rx-x-fx, ry-y-fy, .13))
        shift = np.eye(3)
        shift[:2, 2] = np.asarray(self.origin)-xy
        rear = cv2.warpPerspective(self.empty, self.projection["rear"] @ shift @ self.inverse,
                                   self.sizes["rear"], borderValue=(174,179,183))
        rear[~self.ground["rear"]] = (174,179,183)
        result = dict(front=front, rear=rear)
        for (src, mask), point, theta in zip(self.layers, state["xy_mm"], state["yaw_rad"], strict=True):
            c, s = math.cos(theta), math.sin(theta)
            transform = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            transform[:2, 2] = np.asarray(point)-xy-transform[:2, :2] @ src
            for name, frame in result.items():
                matrix = self.projection[name] @ transform @ self.inverse
                size = self.sizes[name]
                area = cv2.warpPerspective(mask, matrix, size, flags=cv2.INTER_NEAREST)
                use = (area > 0) & self.ground[name]
                if np.any(use):
                    pixels = cv2.warpPerspective(self.texture, matrix, size)
                    frame[use] = pixels[use]
        return result
