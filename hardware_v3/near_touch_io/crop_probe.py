"""Synthetic-only, paired D54 same-raw-image ROI sensitivity. Not deployable calibration."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from hardware_v3.touch_io.calibrate import save
from vision.detect import Calibration
from vision_net.infer import YoloDetector
from .camera import ORIGIN
from .pixels import calibration,glyphs,render


def probe(installed=True):
    cv2.setNumThreads(1)
    lens,plane,h=calibration()
    w,height=lens["profile"]["size"]
    bank=glyphs()
    network=YoloDetector(threads=1)
    inputs=[]
    sha=hashlib.sha256()
    profile=json.loads(Path(__file__).with_name("shadow_profile.json").read_text(encoding="utf8"))
    y_mm,limit_x=np.array(profile["profile"]).T
    v,u=np.mgrid[0:height,0:w]
    xy=cv2.perspectiveTransform(np.stack((u,v),axis=2).astype(np.float64),np.linalg.inv(h))
    masked=xy[:,:,0]<=np.interp(-xy[:,:,1],y_mm,limit_x)
    for label in sorted(bank):
        for i,(angle,y) in enumerate(((0.,72.),(93.,25.),(208.,120.))):
            frame=render(h,bank,[(180.5,y,label,angle)],seed=97+i)
            if installed:frame[masked]=[100,100,100]
            inputs.append((label,angle,y,frame))
            sha.update(frame.tobytes())
    results={}
    # Projection of a point at the bottom sensor boundary onto the z=17 plane.
    q=np.linalg.inv(h)@np.array([w*.5,height,1.])
    limit=float(q[0]/q[2])
    for start in (165,160,155,147):
        points=np.asarray(plane["plane_points_mm"]).copy()
        points[:2,0]=start
        rays=np.column_stack((points,np.ones(4)))@h.T
        pixels=rays[:,:2]/rays[:,2:]
        # No extrapolated image pixels. cv2.warpPerspective supplies its normal
        # constant border when projection leaves the sensor, exactly as in YOLO.
        cal=Calibration(dict(plane,plane_points_mm=points.tolist(),image_points=pixels.tolist()))
        matches=strong=exact=color=wrong=0
        biases=[]
        details=[]
        for label,angle,y,frame in inputs:
            pieces=network.detect(frame,cal,pose=ORIGIN,inventory=False,physical_nms=False)["pieces"]
            near=[v for v in pieces if np.hypot(v["x"]-ORIGIN[0]-180.5,
                     v["y"]-ORIGIN[1]+y)<=30.]
            row=dict(label=label,angle=angle,y_left_mm=y,boxes_in_30mm=len(near))
            if len(near)==1:
                p=near[0]
                matches+=1
                bias=round(p["x"]-ORIGIN[0]-180.5,3)
                biases.append(bias)
                high=p["detector_score"]>=.60
                correct=high and p["team"]+"_"+p["kind"]==label
                exact+=int(correct)
                strong+=int(high)
                color+=int(high and p["team"]==label.split("_")[0])
                wrong+=int(high and p["team"]!=label.split("_")[0])
                row.update(x_bias_mm=bias,pred=p["team"]+"_"+p["kind"],score=p["detector_score"],
                           high_score_exact=correct)
            details.append(row)
        results[str(start)]=dict(original_calibration_domain=start==165,
            min_margin_to_cad_mm=round(start-float(max(limit_x[np.abs(y_mm)<=155])),4) if installed else None,
            closest_edge_margin_px=round(float(min(pixels.min(),(np.array([w,height])-pixels).min())),4),
            outside_sensor_x_depth_mm=round(max(0.,limit-start),4),unique_boxes=matches,
            high_score=strong,high_score_exact=exact,high_score_right_color=color,high_score_wrong_color=wrong,
            median_x_bias_mm=float(np.median(biases)),p95_abs_x_bias_mm=float(np.percentile(abs(np.array(biases)),95)),
            cases=details)
    baseline=results["165"]["cases"]
    for r in results.values():
        r["exact_rescued_vs_165"]=sum(not left.get("high_score_exact",False) and right.get("high_score_exact",False)
                               for left,right in zip(baseline,r["cases"]))
        r["exact_lost_vs_165"]=sum(left.get("high_score_exact",False) and not right.get("high_score_exact",False)
                               for left,right in zip(baseline,r["cases"]))
    return dict(source="synthetic",deployable=False,scope="Synthetic probe only, no calibration exported",
        input_sha256=sha.hexdigest(),image_count=len(inputs),applied_D54_shadows=installed,
        centerline_occlusion_end_mm=float(limit_x[400]) if installed else None,
        network_sha256=hashlib.sha256(Path(network.model_path).read_bytes()).hexdigest(),
        sensor_x_limit_mm=limit,comparisons=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pinhole-only",action="store_true")
    args=parser.parse_args()
    result=probe(not args.pinhole_only)
    save(args.out,result)
    for key,item in result["comparisons"].items():print(key,{k:v for k,v in item.items() if k!="cases"})
