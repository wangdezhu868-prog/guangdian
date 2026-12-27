"""Synthetic D54 image stress with the repository's real CPU ONNX detector.

Not a trained-model holdout. No robot, camera, GPU, or user images required.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import cv2
import numpy as np
from hardware_v3.field import calibrate
from hardware_v3.near import calibrate_d54
from hardware_v3.rival.rig import plane_to_pixel
from hardware_v3.touch_io.calibrate import save
from .camera import Near
from .association import Timeline


def calibration():
    size=[960,540]
    h=plane_to_pixel("front",*size,centers={"front":(137.,47.,240.)},pitch_deg=54.,plane_z_mm=17.)
    p=np.array(calibrate_d54.FIT+calibrate_d54.CHECK)*[1.,-1.]
    q=np.column_stack((p,np.ones(len(p))))@h.T
    plane,_=calibrate_d54.fit(q[:,:2]/q[:,2:],size)
    profile=dict(id="synthetic_D54",size=size,crop=None,lens_position=3.,optics="test")
    k=[[float(h[0,1]),0.,480.],[0.,270./np.tan(np.deg2rad(33.5)),270.],[0.,0.,1.]]
    lens=dict(camera="near",source="synthetic",profile=profile,model="pinhole",reject=[],K=k,
              D=[0.]*5,rectified_K=k)
    plane.update(source="synthetic",profile=profile,lens_spec=calibrate.lens_spec(lens),rectified_K=k)
    return lens,plane,h


def glyphs():
    with np.load(Path(__file__).parents[2]/"vision"/"glyphs.npz",allow_pickle=False) as f:
        return {key:f[key].copy() for key in f.files}


def render(h,bank,items,mask=0.,noise=0.,seed=1):
    """Render onto a large chess-top plane; only the real D54 rectifier crops it."""
    rng=np.random.default_rng(seed)
    surface=np.full((1040,750,3),[183,184,190],np.uint8)
    for x,y,label,angle in items:
        center=(round(x-100),round(520-y))
        i,j=center
        cv2.circle(surface,center,33,(22,21,20),-1,cv2.LINE_AA)
        color=(50,45,213) if label.startswith("red") else (211,224,229)
        cv2.circle(surface,center,28,color,2,cv2.LINE_AA)
        source=bank[label][seed%len(bank[label])]
        glyph=cv2.resize(source,(40,40))
        rotated=cv2.warpAffine(glyph,cv2.getRotationMatrix2D((19.5,19.5),angle,1.),(40,40))
        body=surface[j-20:j+20,i-20:i+20]
        body[rotated>=90]=color
        if mask>0:surface[j-34:j-34+round(68*mask),i-34:i+34]=[155,144,165]
    matrix=h@np.array([[1.,0.,100.],[0.,1.,-520.],[0.,0.,1.]])
    frame=cv2.warpPerspective(surface,matrix,(960,540),borderValue=(135,135,135))
    if noise>0:
        frame=np.clip(frame.astype(np.float32)+rng.normal(0.,noise,size=frame.shape),0,255).astype(np.uint8)
    return frame


def run():
    cv2.setNumThreads(1)
    lens,plane,h=calibration()
    module=Near(lens,plane,"synthetic")
    bank=glyphs()
    groups=[]
    stamps=[20_000_000,70_000_000]
    for name,x,mask,sigma in (("approach",245.,0.,0.),("touch",180.5,0.,0.),
                              ("noise",180.5,0.,16.),("stripe25",180.5,.25,0.),
                              ("stripe50",180.5,.50,0.)):
        seen=strong=correct=wrong=candidate=assigned=wrong_assigned=0
        bare_correct=bare_wrong=0
        errors=[]
        n=0
        for label in sorted(bank):
            for i,(angle,y) in enumerate(((0.,72.),(93.,25.),(208.,120.))):
                raw=render(h,bank,[(x,y,label,angle)],mask=mask,noise=sigma,seed=97+i)
                detections=module.detect(raw)
                n+=1
                close=[v for v in detections if np.hypot(v["x_mm"]-x,v["y_left_mm"]-y)<=30.]
                if len(close)==1:
                    seen+=1
                    one=close[0]
                    errors.append(one["x_mm"]-x)
                    if one["score"]>=.6:
                        strong+=1
                        if one["color"]!=label.split("_")[0]:wrong+=1
                        if one["color"]+"_"+one["kind"]==label:correct+=1
                if x>200:continue
                # Two identical view results, with distinct simulated exposure
                # times, isolate geometry and threshold effects from dynamics.
                frames=[dict(seq=j,sensor_ns=t,received_ns=t+8_000_000,copied_ns=t+9_000_000,
                            ready_ns=t+35_000_000,active=True,exposure_us=700.,candidates=detections)
                        for j,t in enumerate(stamps)]
                answer=Timeline(frames,7.).attribute(
                    dict(pressed=True,channel=1,sample_ns=90_000_000,rx_ns=96_000_000,ready_ns=97_000_000),
                    240_000_000)
                bare=[dict(r,candidates=[{k:v for k,v in c.items() if k!="palette_choice"}
                     for c in r["candidates"]]) for r in frames]
                comparison=Timeline(bare,7.).attribute(
                    dict(pressed=True,channel=1,sample_ns=90_000_000,rx_ns=96_000_000,ready_ns=97_000_000),
                    240_000_000)
                if comparison["color"]:
                    if comparison["color"]==label.split("_")[0]:bare_correct+=1
                    else:bare_wrong+=1
                if answer["color"]:
                    assigned+=1
                    if answer["color"]!=label.split("_")[0]:wrong_assigned+=1
                    if answer["color"]==label.split("_")[0]:candidate+=1
        groups.append(dict(test=name,x_mm=x,occlusion_width_fraction=mask,noise_sd=sigma,frames=n,
                       one_box_near_truth=seen,high_score=strong,high_score_wrong_color=wrong,
                       high_score_exact_class=correct,
                       median_center_x_bias_mm=float(np.median(errors)) if errors else None,
                       no_palette_correct=bare_correct if x<200 else None,
                       no_palette_wrong=bare_wrong if x<200 else None,
                       delayed_color_correct=candidate if x<200 else None,
                       delayed_wrong=wrong_assigned if x<200 else None,
                       delayed_unknown=n-assigned if x<200 else None))
    return dict(source="synthetic",backend="CPU",network_sha256=module.model,groups=groups,
          note="Bundled glyphs, geometry probes only. Repeated frozen inputs are not independent observations.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    result=run()
    save(a.out,result)
    for case in result["groups"]:print(case)
