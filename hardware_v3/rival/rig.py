"""Synthetic pinhole for tests. For the actual rig use measured homographies."""
import math
import numpy as np

from .tracker import NOMINAL, _rotation, CameraPlane

ANGLES = {"front": 0., "rear": 180., "right": 90., "left": -90.}


def resized_calibration(config, size_px=(320,192), *, content_xywh=None):
    """Full-frame cv2.resize, optionally padded at an exact integer offset."""
    w,h=size_px
    x,y,cw,ch=(0,0,w,h) if content_xywh is None else content_xywh
    if not (0<=x<x+cw<=w and 0<=y<y+ch<=h):
        raise ValueError("padding must describe the entire source image")
    scale=np.array([cw,ch])/np.asarray(config["image_size_px"],dtype=float)
    pixels=(np.asarray(config["image_points"])+.5)*scale-.5+[x,y]
    if (pixels<0).any() or (pixels>=[w,h]).any():
        raise ValueError("calibration falls outside resized pixel centers")
    return dict(config,image_size_px=list(size_px),image_points=pixels.tolist())


def plane_to_pixel(camera="front", width=320, height=192, *, centers=NOMINAL,
                   pitch_deg=31., hfov_deg=102., vfov_deg=67., plane_z_mm=0.):
    """3x3 H: [robot-forward mm, robot-right mm, 1] -> [u*d, v*d, d]."""
    center = np.asarray(centers[camera], dtype=float)
    dh = center[2] - plane_z_mm
    r = _rotation(-ANGLES[camera])
    forward, right = np.column_stack((r, -r @ center[:2]))
    vertical = np.array([0., 0., dh])
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    fx = width / 2 / math.tan(math.radians(hfov_deg / 2))
    fy = height / 2 / math.tan(math.radians(vfov_deg / 2))
    depth = c * forward + s * vertical
    return np.stack([width/2 * depth + fx * right,
                     height/2 * depth + fy * (c * vertical - s * forward), depth])


def from_homography(H, image_size_px, image_points, plane_z_mm=0.):
    """Convert a plane-to-pixel mapping on a validated four-corner domain."""
    corners = np.asarray(image_points, dtype=float)
    w, h = image_size_px
    if corners.shape != (4, 2) or (corners < 0).any() or (corners >= [w,h]).any():
        raise ValueError("Expected four in-image pixel corners")
    inv = np.linalg.inv(np.asarray(H, dtype=float))
    xy = np.column_stack((corners, np.ones(4))) @ inv.T
    if np.any(xy[:, 2] <= 1e-10):
        raise ValueError("A corner is above the horizon or the H sign is reversed")
    points = xy[:, :2] / xy[:, 2:]
    return dict(frame="robot", image_size_px=[w,h], image_points=corners.tolist(),
                plane_points_mm=points.tolist(), plane_z_mm=plane_z_mm, pixels_per_mm=1.)


def ideal_calibrations(width=320, height=192, *, centers=NOMINAL, max_depth_mm=3000.,
                       plane_z_mm=0., **optics):
    """Simulation only. Defaults match rival_vision.scenes.intrinsics."""
    cals = {}
    for name, center in centers.items():
        H = plane_to_pixel(name, width, height, centers=centers, plane_z_mm=plane_z_mm, **optics)
        xy = np.asarray(center[:2]) + _rotation(ANGLES[name])[:,0] * max_depth_mm
        p = H @ np.r_[xy, 1.]
        v = max(0., p[1]/p[2])
        corners = [[0,v], [width-1,v], [width-1,height-1], [0,height-1]]
        cfg = from_homography(H, [width,height], corners, plane_z_mm)
        CameraPlane(name, cfg, center)
        cals[name] = cfg
    return cals
