"""D54 lens checking, raw-frame rectification and existing CPU YOLO11n inference."""
from __future__ import annotations
import hashlib
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.field import calibrate,d54
from hardware_v3.touch_io.reader import require
from vision.detect import Calibration,VALUES,face_masks,PATCH,RADIUS

ORIGIN=(1500.,1000.,0.) # Detector's temporary coordinate transform. Never a measured world pose.


class Near:
    def __init__(self,lens,plane,source="pi",network=None):
        index=dict(source=source,profiles={"near":lens["profile"]})
        d54.check_binding("near",index,plane,lens)
        require(plane["rectified_K"]==lens["rectified_K"],"different rectification")
        self.cal=Calibration(plane)
        self.mapping=calibrate.mappings(lens)
        self.size=tuple(self.cal.source_size)
        inside=np.zeros((self.size[1],self.size[0]),np.uint8)
        cv2.fillConvexPoly(inside,np.rint(self.cal.source).astype(np.int32),255)
        self.checked=inside
        if network is None:
            from vision_net.infer import YoloDetector
            network=YoloDetector(threads=1)
        self.network=network
        self.model=hashlib.sha256(Path(network.model_path).read_bytes()).hexdigest() if hasattr(
                network,"model_path") else "test_fixture"
        require(source=="synthetic" or self.model!="test_fixture","real detector required")

    def detect(self,raw):
        require(raw.dtype==np.uint8 and raw.shape==(self.size[1],self.size[0],3),"raw BGR")
        frame=cv2.remap(raw,*self.mapping,cv2.INTER_LINEAR)
        packet=self.network.detect(frame,self.cal,pose=ORIGIN,inventory=False,physical_nms=False)
        # No physical-distance suppression. A second weak candidate can invalidate attribution.
        out=[]
        # Reuse the project's independent glyph-colour rule strictly as a veto.
        # A frame never receives extra YOLO candidates from this check.
        masked=cv2.bitwise_and(frame,frame,mask=self.checked)
        for p in packet["pieces"]:
            pos=(np.array([p["x"]-ORIGIN[0],p["y"]-ORIGIN[1]])-self.cal.minimum)*self.cal.scale
            scale=PATCH/(2.*RADIUS*self.cal.scale)
            crop=np.array([[scale,0.,39.5-scale*pos[0]],[0.,scale,39.5-scale*pos[1]],[0.,0.,1.]])
            tile=cv2.warpPerspective(masked,crop@self.cal.transform,(PATCH,PATCH))
            counts={k:cv2.countNonZero(v) for k,v in face_masks(tile).items()}
            choice=max(counts,key=counts.get)
            if counts[choice]<36 or counts[choice]/max(1,sum(counts.values()))<.65:choice=None
            out.append(dict(x_mm=round(p["x"]-ORIGIN[0],3),y_left_mm=round(ORIGIN[1]-p["y"],3),
               color=p["team"],kind=p["kind"],score=p["detector_score"],
               palette_choice=choice,mask_counts=counts,image_xy=p["image_xy"]))
        return out


def validate_observations(objects):
    require(type(objects) is list and len(objects)<=128,"bad candidate list")
    for obj in objects:
        x,y,q=(obj[k] for k in ("x_mm","y_left_mm","score"))
        require(165.-.1<=x<=615.1 and 0<=q<=1 and obj["color"] in ("red","white",None)
              and obj["kind"] in (*VALUES,"unknown"),"outside D54 or invalid identity")
        frac=(x-165.)/450.
        require(-155.-285.*frac-.15<=y<=155.+205.*frac+.15,"not in D54 surveyed polygon")
        if "image_xy" in obj:
            require(len(obj["image_xy"])==2 and np.isfinite(obj["image_xy"]).all(),"bad pixels")
