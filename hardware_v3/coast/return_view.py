"""Offline return-leg geometry at a single exposure. Never a sensor reading.

    mask = observe((750., 1000.), [(300., 1000.), (1100., 1020.)])
    # mask["front"] == [0], mask["rear"] == [1], mask["visible"] == [0, 1]

Field mm, locked yaw 180 degrees, front towards the home end (-X). Indices
are zero-based in this call's list. Evaluate independent timestamps separately.
Use ReturnView(planes, centers=centers) for repeated calls with front/rear
17 mm calibration files from hardware_v3.field.survey. Without planes the
fixture is the symmetric synthetic stock rig of rival_vision.closed_loop.

An equal-height, non-overlapping chess top cannot hide another flat top
(hardware_v3.far_gate.optics.ahead). Optional opponent geometry uses the
opaque 294 x 294 x 140 mm prism of hardware_v3.dual_gate.study.visibility.
No wall, external object, custom body shadow, tilt, blur or recognition model.
"""
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np

from hardware_v3.rival.rig import ideal_calibrations
from hardware_v3.rival.tracker import NOMINAL
from vision.detect import Calibration, RADIUS
from vision.tracking import _full_disc_in_polygon

VIEWS = ("front", "rear")
TOP = 17.


def _xy(pair):
    try:
        x,y = pair
        if isinstance(x,bool) or isinstance(y,bool) or not (isfinite(x) and isfinite(y)):
            raise ValueError
    except (TypeError,ValueError):
        raise ValueError("expected a finite (x, y) in millimetres") from None
    return float(x),float(y)


def _synthetic():
    # See closed_loop.synthetic. Rear chess texture replacements used by
    # moving_view have a smaller board-specific ROI and are not used here.
    rig = ideal_calibrations(centers={k:NOMINAL[k] for k in VIEWS},
                             plane_z_mm=TOP, max_depth_mm=1100.)
    return {k:dict(cfg,pixels_per_mm=.5,camera=k,source="synthetic")
            for k,cfg in rig.items()}


def _shadow(eye, enemy):
    """Convex hull of the eight prism vertices projected onto the top plane."""
    ex,ey,h = eye
    x,y = enemy
    factor = (h-TOP)/(h-140.)
    base = [(x+dx,y+dy) for dx in (-147.,147.) for dy in (-147.,147.)]
    roof = [(ex+factor*(a-ex),ey+factor*(b-ey)) for a,b in base]
    return cv2.convexHull(np.float32(base+roof))


class _View:
    def __init__(self,name,config,eye):
        if (config.get("camera")!=name or config.get("plane_z_mm")!=TOP or
                config.get("frame")!="robot"):
            raise ValueError("need matching front/rear 17 mm robot-frame surveys")
        cal = self.cal = Calibration(config)
        size = np.asarray(cal.source_size)
        if (size.shape!=(2,) or not np.isfinite(size).all() or
                np.any(cal.source<0.) or np.any(cal.source>=size)):
            raise ValueError("invalid rectified image bounds")
        # Exactly the polygon reported by vision_net.infer before a field
        # transform. Translation and a half-turn preserve circle membership.
        polygon = [cal.to_field(p,(0.,0.,0.)).tolist() for p in cal.target_polygon]
        sign = 1 if name=="front" else -1
        if any(sign*x<=0 for x,_ in polygon):
            raise ValueError("camera points to the wrong end")
        self.full = _full_disc_in_polygon(polygon,RADIUS)
        self.center = _full_disc_in_polygon(polygon,0.)
        self.eye = eye
        if eye is not None:
            ex,ey,h = eye
            if not (0.<sign*ex<=150. and abs(ey)<=150. and 140.<h<=300.):
                raise ValueError("invalid eye for opponent shadow")

    def pixel(self,point):
        # Only called for points inside the calibrated ROI. Never extrapolate
        # to the far side of the horizon or report raw distorted pixel positions.
        cal = self.cal
        u,v = (point-cal.minimum)*cal.scale
        p = cal.inverse @ (u,v,1.)
        return (p[:2]/p[2]).tolist()


class ReturnView:
    """Precompute both convex inclusion tests and rectified pixel transforms."""
    def __init__(self,planes=None,*,centers=None):
        nominal = planes is None
        if nominal:
            if centers is not None:
                raise ValueError("custom optical centers require matching planes")
            planes = _synthetic()
            centers = NOMINAL
        if set(planes)!=set(VIEWS):
            raise ValueError("front and rear planes required")
        self.source = planes["front"].get("source")
        if self.source not in ("synthetic","pi") or planes["rear"].get("source")!=self.source:
            raise ValueError("unknown or mixed calibration sources")
        if centers is not None and not all(k in centers for k in VIEWS):
            raise ValueError("front and rear optical centers required")
        self.rig = "stock_31_synthetic" if nominal else "supplied_planes"
        self.views = {k:_View(k,planes[k],None if centers is None else tuple(centers[k]))
                      for k in VIEWS}

    def observe(self,car_mm,pieces_mm,*,opponent_mm=None,details=False):
        """Full-disc and looser center-only lists on the same single exposure.

        details=True also reports the checked view, rejection reason and
        projected undistorted center pixel for each in-domain input.
        """
        mx,my = _xy(car_mm)
        shadows = {}
        if opponent_mm is not None:
            ox,oy = _xy(opponent_mm)
            for k,cam in self.views.items():
                if cam.eye is None:
                    raise ValueError("opponent shadows require matching optical centers")
                shadows[k] = _shadow(cam.eye,(mx-ox,my-oy))
        result = dict(source=self.source, rig=self.rig, scope="geometry_only",
                      opponent_shadow=bool(shadows), visible=[], center_visible=[],
                      front=[], rear=[], front_center=[], rear_center=[])
        if details:
            result["pieces"] = []
        for i,xy in enumerate(pieces_mm):
            x,y = _xy(xy)
            # Vision axes are forward/right. A 180 degree rotation negates
            # both field axes, not just X. Both calibrated half-planes were
            # checked in _View; a center can be in at most one of them.
            u,v = mx-x,my-y
            k = "front" if u>=0. else "rear"
            cam = self.views[k]
            inside = cam.center(u,v)
            center = full = False
            reason = "outside_roi"
            if inside:
                # Signed polygon distance is positive on the blocked side.
                gap = (-cv2.pointPolygonTest(shadows[k],(u,v),True)
                       if shadows else float("inf"))
                center = gap>0.
                if center:
                    result["center_visible"].append(i)
                    result[k+"_center"].append(i)
                    if not cam.full(u,v):
                        reason = "rim_outside_roi"
                    elif gap<=RADIUS:
                        reason = "rim_shadow"
                    else:
                        reason = "full_disc"
                        full = True
                        result["visible"].append(i)
                        result[k].append(i)
                else:
                    reason = "center_shadow"
            if details:
                result["pieces"].append(dict(index=i,camera=k,reason=reason,
                    center_visible=center,visible=full,
                    rectified_uv_px=cam.pixel((u,v)) if inside else None))
        return result


@lru_cache(maxsize=1)
def _default():
    return ReturnView()


def observe(car_mm,pieces_mm,*,opponent_mm=None,planes=None,centers=None,details=False):
    """Read-only helper. Reuses the nominal synthetic rig across exposures."""
    view = (_default() if planes is None and centers is None
            else ReturnView(planes,centers=centers))
    return view.observe(car_mm,pieces_mm,opponent_mm=opponent_mm,details=details)
