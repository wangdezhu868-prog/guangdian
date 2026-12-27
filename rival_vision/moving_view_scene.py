"""Calibrated, contact-free synthetic scene. Only raw images leave the renderer."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from hardware_v3.rival.rig import plane_to_pixel
from . import closed_loop as loop
from .paired_fix import board_scene
from .scenes import scene


class Scene:
    """The 14 tops are a fixed planar texture. The front robot is redrawn in 3D."""
    def __init__(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup, *rig = loop.synthetic(root)
            folder, _, labels = board_scene(root, setup, rig)
            self.rig = rig
            self.texture = loop.session.load_image(folder/"rear_0.png", labels["rear_size"])
        self.pieces = labels["expected_xy_mm"]
        self.origin = tuple(labels["pose"][:2])
        self.centers = rig[2]
        self.sizes = {k:tuple(v["profile"]["size"]) for k,v in rig[0].items()}
        self.projection = {k:plane_to_pixel(k, *size, centers=self.centers, plane_z_mm=17.)
                           for k,size in self.sizes.items()}
        self.inverse = np.linalg.inv(self.projection["rear"])
        self.mask = np.zeros(self.texture.shape[:2], np.uint8)
        angles = np.linspace(0., 2*math.pi, 64, endpoint=False)
        circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)*33.5
        for point in self.pieces:
            xyz = circle + np.asarray(point)-self.origin
            uv = cv2.perspectiveTransform(xyz[None], self.projection["rear"])[0]
            cv2.fillConvexPoly(self.mask, np.rint(uv).astype(np.int32), 255)
        # The inverse ground-plane projection above the horizon is invalid.
        self.ground = {}
        for k, (w,h) in self.sizes.items():
            inv = np.linalg.inv(self.projection[k])
            v,u = np.mgrid[:h,:w]
            self.ground[k] = inv[2,0]*u + inv[2,1]*v + inv[2,2] > 0.

    @staticmethod
    def rival(t_s):
        # At exposure 50+150*i ms this reproduces closed_loop.synthetic
        # with its own starting position translated to the board fixture.
        i = (t_s-.05)/.15
        return 2326.-6.*i, 870.+10.*i

    def boundary(self, xy, t_s):
        """End the fixture before unsupported motion. Never an input to the actor."""
        x, y = xy
        if not (147. < x < 2853. and 147. < y < 1853.):
            return "wall"
        if any(math.hypot(max(0., abs(px-x)-147.), max(0., abs(py-y)-147.)) <= 33.5
               for px,py in self.pieces):
            return "piece"
        rx, ry = self.rival(t_s)
        # Conservative axis-aligned envelope for a rotated 300 mm opponent.
        if max(abs(rx-x), abs(ry-y)) <= 147.+150.*(math.cos(.13)+math.sin(.13)):
            return "rival"
        if not 165. < rx-x-self.centers["front"][0] < 2640.:
            return "outside_front_model"
        return None

    def frames(self, xy, t_s):
        rx, ry = self.rival(t_s)
        x, y = xy
        fx, fy, _ = self.centers["front"]
        front, _ = scene(726161, target=True, pose=(rx-x-fx, ry-y-fy, .13))
        if tuple(xy) == self.origin:
            return dict(front=front, rear=self.texture.copy())
        shift = np.eye(3)
        shift[:2,2] = np.asarray(self.origin)-xy
        result = {}
        for k in ("front", "rear"):
            # Always sample the original 17 mm texture, never a previous frame.
            matrix = self.projection[k] @ shift @ self.inverse
            size = self.sizes[k]
            pixels = cv2.warpPerspective(self.texture, matrix, size, borderValue=(174,179,183))
            if k == "front":
                mask = cv2.warpPerspective(self.mask, matrix, size, flags=cv2.INTER_NEAREST)
                use = (mask > 0) & self.ground[k]
                front[use] = pixels[use]
                result[k] = front
            else:
                pixels[~self.ground[k]] = (174,179,183)
                result[k] = pixels
        return result
