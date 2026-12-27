"""Deterministic synthetic replay including camera pixels, independent clocks and wire bytes.

No devices are required. Injected speeds, accelerations and tolerances are test
fixtures only. They do not represent the braking capabilities of any robot.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import reduce
from operator import xor
import struct
import math
import numpy as np
import cv2
from hardware_v3.field.session import write,read
from .log import Recorder,CLOCK,HORIZONS
from .overhead import GROUND,lens_hash,dictionary,detector
from .capture import corners
from .analysis import analyze


T0=1_000_000_000_000
O0=127_000_000_000
K=[[1700.,0.,728.],[0.,1700.,544.],[0.,0.,1.]]
PLATE=np.array([[-25,-25],[25,-25],[25,25],[-25,25]],float)
DURATION=7.5


def configuration(mode="fixed_brake",run_id="SYN-1",sync="shared_host"):
    tag=dict(size_mm=[294.,294.],height_mm=260.,black_mm=50.,offset_forward_right_mm=[0.,0.],
        yaw_offset_deg=0.)
    return dict(schema=1,run_id=run_id,setup_id="SYN-fixture",source="synthetic",mode=mode,
        world_from_bench_mm_deg=[0.,0.,0.],own=dict(tag),dummy=dict(tag),
        optics=dict(minimum_side_px=22.,max_anchor_error_mm=6.,max_side_error_mm=4.,
                    max_exposure_us=2000.),
        sync=dict(mode=sync,overhead_levels=[70,180],onboard_levels=[70,180],
                  onboard_readout_bound_ms=8.,rate_error_ppm=150.),
        analysis=dict(max_frame_gap_ms=55.,max_sync_ms=40.,stationary_radius_mm=4.,
            stationary_yaw_deg=2.,speed_window_s=.16,rest_duration_s=.5,max_tx_gap_ms=80.,
            pre_duration_s=.5,rest_speed_mm_s=16.,max_prediction_age_ms=180.,
            reference_error_mm=4.,reference_yaw_error_deg=1.5,reserve_mm=50.,
            relative_edge_speed_bound_mm_s=600.))


def motion(t,mode,speed=300.,delay=.10,ramp=.4,target_x=1250.,sideways=False):
    u=max(0.,min(ramp,t-1.5-delay))
    advance=speed*(max(0.,min(1.5+delay,t))+u-.5*u*u/ramp)
    body_v=speed*(1.-u/ramp)
    if mode=="hand_dummy":
        q=math.pi*(max(1.,min(t,4.5))-1.)/1.75
        return [230.,500.],[975.+175.*math.cos(q),500.+105.*math.sin(q)],0.
    if sideways: return [500.,750.-advance],[500.,-200.],body_v
    return [230.+advance,500.],[target_x,500.],body_v


def project(identifier,pos,rng=None,sigma=0.):
    height=260. if identifier in (4,6) else 0.
    q=[728.,544.]+1700.*(PLATE+pos-[750.,500.])/(2400.-height)
    if sigma: q+=rng.normal(0.,sigma,q.shape)
    return q.tolist()


def pixel_frame(points,lens):
    """Actual 4x4_50 raster markers. Used for a detector-through-pose smoke test."""
    gray=np.full((1088,1456),255,np.uint8)
    for key,q in points.items():
        x,y=np.round(np.asarray(q)[0]).astype(int)
        size=round(q[1][0]-q[0][0])
        gray[y:y+size,x:x+size]=cv2.aruco.generateImageMarker(dictionary(),int(key),size)
    return corners(gray,detector(),lens)


def wire(payload):
    return payload+bytes([reduce(xor,payload),0x7d])


def trial(root,mode="fixed_brake",*,optical=False,seed=17,sigma=0.,loss=False,pixels=False,
          ready_delay=.045,prediction_delay=.06,missing_span=(),drop_tx=False,
          disabled=False,shift_anchors=False,moved=False,show_motion=True,**params):
    root=Path(root)
    paths=dict(body=root/"body.jsonl",settings=root/"settings.json",
               lens=root/"lens.json",log=root/"corners.json")
    rng=np.random.default_rng(seed)
    s=configuration(mode,"SYN-"+root.name,"optical" if optical else "shared_host")
    lens=dict(source="synthetic",reject=[],camera="front",profile=dict(id="SIM",size=[1456,1088],
              crop=None,lens_position=None,optics="SIM"),K=K,rectified_K=K,D=[0.]*5,model="pinhole")
    write(paths["settings"],s)
    write(paths["lens"],lens)
    edges=[-2.55,-1.81,-.97,8.3,9.45,10.17]
    def illumination(t): return 30. if sum(t>=u for u in edges)%2==0 else 230.
    def ns(t): return T0+round(t*1.e9)
    def pose(t): return motion(t,mode,**params)
    frames=[]
    count=range(-150,536) if optical else range(-3,379)
    for i in count:
        t=i*.02
        a,b,v=pose(t)
        if moved and t>3.: b[0]+=30.
        tags={**GROUND,4:a}
        if mode!="open_brake": tags[6]=b
        if shift_anchors and t>1.: tags[5]=(800.,0.)
        q={str(k):project(k,p,rng,sigma) for k,p in tags.items()}
        if loss and i%43==7: q.pop("4")
        if i in missing_span: q.pop("4",None)
        if pixels and 0<=i<10: q=pixel_frame(q,lens)
        x=O0+round(t*1.e9/1.000050) if optical else ns(t)
        frames.append(dict(sensor_ns=x-500_000,received_ns=x+5_000_000,processed_ns=x+8_000_000,
                       seq=i+200,exposure_us=1000.,level=illumination(t) if optical else None,corners=q))
    write(paths["log"],dict(schema=1,source="synthetic",clock=CLOCK,
             boot="SYNTHETIC-TOP" if optical else "SYNTHETIC-BODY",
             run_id=s["run_id"],events=frames,lens=lens_hash(lens),camera="front",profile=lens["profile"]))
    with Recorder(paths["body"],s["run_id"],source="synthetic") as log:
        log.segment(ns(0.),ns(DURATION))
        if optical:
            for i in count: log.light(ns(.02*i)-500_000,1000.,illumination(.02*i))
        visible=[]
        for i in range(151):
            t=i/20
            a,b,v=pose(t)
            if mode=="open_brake": seen=estimate=None
            else:
                seen=np.array(b)+[3.,-4.]
                # Causal backward difference baseline, no peek at the next frame.
                estimate=(np.array(b)-pose(t-.05)[1])/.05
            if loss and i%15==7: seen=estimate=None
            if not (loss and i%13==8):
                log.camera(i,ns(t),ns(t+.012),ns(t+ready_delay),seen,estimate)
                visible.append((i,ns(t+ready_delay)))
            if mode!="hand_dummy":
                velocity=round(params.get("speed",300.)) if i<30 and show_motion else 0
                lateral=params.get("sideways",False)
                tx=wire(struct.pack(">BBBhhh",0x7b,0,0,0 if lateral else velocity,
                    velocity if lateral else 0,0))
                # Reserve another cycle so the linked image is already available.
                seq=next((k for k,r in reversed(visible) if r<=ns(t-.010)),None)
                if not (drop_tx and i==10):
                    log.tx(ns(t),tx,ns(t-.005),frame_seq=seq,brake=i==30)
                fb=wire(bytes([0x7b,int(disabled)])+struct.pack(">9hH",0 if lateral else round(v),
                    round(v) if lateral else 0,0,0,0,0,0,0,0,12000))
                log.feedback(ns(t),fb)
            elif i%8==0:
                # A deliberately known-error oracle to test scoring only. Not a trained policy.
                pred={h:np.array(pose(t+h)[1])+[6.,8.] for h in HORIZONS}
                log.forecast(ns(t),ns(t+prediction_delay),pred)
    return paths


def run(folder):
    cv2.setNumThreads(1)
    jobs=dict(ideal_fixed={},open_lateral=dict(mode="open_brake",sideways=True),
         pixels=dict(pixels=True),dual_clock=dict(optical=True),
         noise_loss=dict(sigma=.13,loss=True,seed=71,optical=True),
         delayed_brake=dict(delay=.22),contact=dict(target_x=1040.),
         hand=dict(mode="hand_dummy"),late=dict(mode="hand_dummy",prediction_delay=1.25),
         hand_stress=dict(mode="hand_dummy",optical=True,loss=True,sigma=.13,ready_delay=.24),
         occlusion=dict(missing_span=range(65,73)),missing_command=dict(drop_tx=True),
         shifted_anchor=dict(shift_anchors=True),moved_dummy=dict(moved=True),drive_disabled=dict(disabled=True))
    out={}
    for k,params in jobs.items():
        sub=folder/k
        paths=trial(sub,**params)
        try: report=analyze(**paths)
        except ValueError as exc:
            out[k]=dict(rejected=str(exc))
            continue
        write(sub/"report.json",report)
        b=report["braking"]
        winner=report["opponent"]
        out[k]=dict(rejected=False,uncertainty_ms=report["reference"]["uncertainty_ms"],
               ref_missing=report["reference"]["own"]["missing"],
               missing_camera_seq=report["perception"]["missing_seq"],clearance=report["clearance"])
        if b:
            out[k].update(speed=b["pre_speed_mm_s"],from_tx=b["from_tx"],
                          from_sensor=b["from_sensor"],velocity_error=b["pre_tx_error_mm_s"])
        if winner and not b:
            out[k].update(model={h:winner["by_horizon_s"][h] for h in ("1.2","3.0")})
    return dict(source="synthetic",description="Injected fixtures only. Oracle tests target alignment, not prediction quality.",
        injected=dict(cruise_mm_s=300.,zero_tx_s=1.5,delay_s=.10,deceleration_s=.4,post_tx_mm=90.,
             fixed_gap_mm=186.,sensor_to_ready_ms=45.,model_endpoint_error_mm=10.),
        results=out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--keep",type=Path)
    args=cli.parse_args()
    if args.keep:
        args.keep.mkdir(exist_ok=False,parents=True)
        summary=run(args.keep)
    else:
        with TemporaryDirectory() as name: summary=run(Path(name))
    write(args.out,summary)
    print({k:v["rejected"] for k,v in summary["results"].items()})
