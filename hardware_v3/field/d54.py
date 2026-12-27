"""Validate one same-Pi D54 session and replay it into NearStack. No device I/O."""
from pathlib import Path
import argparse
import json
import numpy as np
import cv2
from vision.detect import Calibration
from . import calibrate,session,survey

MOUNTS={"front":"stock","near":"D54"}


def check_binding(name,index,cfg,lens):
    if (cfg.get("camera")!=name or cfg.get("mount")!=MOUNTS[name]
        or cfg.get("frame")!="robot" or cfg.get("plane_z_mm")!=17.
        or cfg.get("source")!=index["source"] or cfg.get("profile")!=index["profiles"][name]
        or cfg.get("image_size_px")!=lens["profile"]["size"]
        or cfg.get("lens_spec")!=calibrate.lens_spec(lens)):
        raise ValueError(f"{name}: camera, mount, source or optics mismatch. Fit via field.survey")
    points=survey.layout(name,MOUNTS[name])[:4]*[1,-1]
    if not np.array_equal(cfg["plane_points_mm"],points):
        raise ValueError(f"{name}: wrong robot axes or calibration footprint")
    cal=Calibration(cfg)
    if (cal.source<0).any() or (cal.source>=cal.source_size).any():
        raise ValueError(f"{name}: virtual image corner")
    # A lens can be valid over 94% globally but lose a corner in this ROI.
    x,y=calibrate.prepare(index,name,lens)
    w,h=cal.source_size
    valid=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
    region=np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(region,np.rint(cal.source).astype(np.int32),1)
    if np.any((region!=0)&~valid):
        raise ValueError(f"{name}: rectification clips the surveyed area")


class Pair:
    """Lens-bound front/near planes. Exposure and copy-ready stamps stay distinct."""
    def __init__(self,folder,lenses,planes,*,synthetic=False):
        self.folder=Path(folder)
        self.index=session.load(self.folder)
        expected="synthetic" if synthetic else "pi"
        if self.index["source"]!=expected or set(self.index["profiles"])!=set(MOUNTS):
            raise ValueError("expected one front + near session with matching origin and source")
        self.models={}
        self.planes={}
        for name in MOUNTS:
            lens=session.read(Path(lenses)/(name+".json"))
            plane=session.read(Path(planes)/(name+".json"))
            check_binding(name,self.index,plane,lens)
            self.models[name]=lens
            self.planes[name]=plane
        streams=[session.saved(self.index,k) for k in MOUNTS]
        groups=session.pairs(*streams,limit=session.skew_limit(self.index))
        self.count=0
        self.near_later=0
        for front,near in groups:
            age=max(front["copied_ns"],near["copied_ns"])-min(front["sensor_ns"],near["sensor_ns"])
            if age>=session.STALE_NS: continue
            self.count+=1
            self.near_later+=int(near["sensor_ns"]-front["sensor_ns"]>10)
        if not self.count: raise ValueError("no valid saved D54 pair")

    def stack(self,front_center,**kwargs):
        """front_center is the measured primary optical centre in x-forward, y-right, z-up."""
        from rival_vision.near import NearStack
        return NearStack(self.planes,centers={"front":front_center},**kwargs)

    def frames(self,*,front_only=False):
        """For a separate primary-only playback keep every valid front exposure."""
        # Protect the time origin if a different session replaces the directory.
        if session.load(self.folder)!=self.index: raise ValueError("session changed")
        models={"front":self.models["front"]} if front_only else self.models
        yield from calibrate.replay(self.folder,models)

    def summary(self):
        report=session.audit(self.index)
        report["saved_replay_pairs"]=self.count
        report["saved_near_later_than_front_over_10ns"]=self.near_later
        report["origin_ns"]=self.index["origin_ns"]
        return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    p.add_argument("lenses",type=Path)
    p.add_argument("planes",type=Path)
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    pair=Pair(a.session,a.lenses,a.planes,synthetic=a.synthetic)
    report=pair.summary()
    if a.out: session.write(a.out,report)
    print(json.dumps(report,indent=2))
