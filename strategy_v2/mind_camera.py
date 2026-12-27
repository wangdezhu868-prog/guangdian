"""Fuse already calibrated front, rear and optional side camera detections."""
import math

from strategy_v2.portable.belief import BeliefStateCPU
from strategy_v2.portable_runtime import _camera_coverage
from vision.tracking import VALUES


def combine(frames, *, skew=.035, radius=32.):
    """frames: {camera name: (exposure_s, field_packet)} for ONE exposure group.

    Each piece must have been projected at its own exposure pose. Input camera
    times use the same clock. Drop stale views and never turn a blind gap into
    an observed empty strip. A detection can join at most one from each camera.
    """
    if not frames or not 0<=skew<.15 or not 0<radius<33.5:
        raise ValueError("Need frames and physically plausible gates")
    if not all(math.isfinite(t) and t>=0 for t,_ in frames.values()):
        raise ValueError("Check exposure clock")
    newest=max(t for t,_ in frames.values())
    polygons,used,rows=[],[],[]
    for name,(t,p) in sorted(frames.items()):
        if newest-t>skew+1e-9:
            continue
        if p.get("frame")!="field" or p.get("units")!="mm" or not p.get("visible_polygon_mm"):
            raise ValueError("Calibrated field coordinates and each camera's coverage required")
        _camera_coverage(p)
        polygons.append(p["visible_polygon_mm"])
        used.append(name)
        for det in p["pieces"]:
            x,y=float(det["x"]),float(det["y"])
            conf=float(det.get("confidence",det.get("detector_score",.5)))
            if not (0<=x<=3000 and 0<=y<=2000 and 0<=conf<=1):
                continue
            rows.append(dict(det,x=x,y=y,last_seen=t,age_s=newest-t,confidence=conf,view=name))
    clusters=[]
    distance=lambda a,b: math.hypot(a["x"]-b["x"],a["y"]-b["y"])
    for r in sorted(rows,key=lambda d:-d["confidence"]):
        choices=[c for c in clusters if all(m["view"]!=r["view"] and distance(r,m)<radius for m in c)]
        if choices:
            min(choices,key=lambda c:distance(r,c[0])).append(r)
        else:
            clusters.append([r])
    pieces=[]
    for i,c in enumerate(clusters):
        # The newest geometry wins. Never manufacture a value on disagreement.
        a=dict(max(c,key=lambda m:(m["last_seen"],m["confidence"])))
        a["id"]=i+1
        a["views"]=[m["view"] for m in c]
        for key,allowed in (("team",{"red","white"}),("kind",set(VALUES))):
            known={m.get(key) for m in c if m.get(key) in allowed and m.get(key+"_confidence",1.)>=.5}
            if len(known)!=1:
                a[key],a[key+"_confidence"]="unknown",0.
                if key=="kind":
                    a["value"]=None
            else:
                name=next(iter(known))
                a[key]=name
                a[key+"_confidence"]=max(m.get(key+"_confidence",1.) for m in c if m.get(key)==name)
                if key=="kind":
                    a["value"]=VALUES[name]
        pieces.append(a)
    return dict(units="mm",frame="field",time_s=newest,visible_regions_mm=polygons,
                visible_polygon_mm=[],
                views=used,pieces=pieces)


class MultiBelief(BeliefStateCPU):
    regions=None

    def update(self,car_v2,detections,new_cam,dt_control=.15,coverage=None):
        if self.regions is not None and new_cam:
            # Each individual polygon must contain the whole 67 mm disk.
            tests=[_camera_coverage({"visible_polygon_mm":poly}) for poly in self.regions]
            coverage=lambda x,y:any(check(x,y) for check in tests)
        elif self.regions is not None:
            coverage=lambda x,y:False
        return super().update(car_v2,detections,new_cam,dt_control=dt_control,coverage=coverage)
