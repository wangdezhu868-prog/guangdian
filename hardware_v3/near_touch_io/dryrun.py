"""Raw optical stream + independent timestamped detection fixtures, CPU only."""
from __future__ import annotations
import argparse
from functools import lru_cache
from pathlib import Path
from random import Random
import csv
import cv2
from hardware_v3.touch_io.dryrun import synthetic
from hardware_v3.touch_io.calibrate import save,digest
from .heads import fit
from .replay import replay
from .audit import evaluate


@lru_cache(None)
def calibration(count):
    return fit([synthetic("single",i) for i in ([1] if count==1 else [1,0])])


def session(case="clear",*,noise=0.,drop=0.,flip=0.,seed=9,delay_ms=45,fixture="static"):
    rng=Random(seed)
    channel=0 if case=="half_B" else 1
    dual=case in ("half_B","two_halves")
    active=[channel] if not case=="two_halves" else [1,0]
    cfg=calibration(2 if dual else 1)
    def motion(t):
        x=[0.]*8
        if .8<=t<1.6:
            for i in active:x[i]=.18 if case=="weak" else .71
        return x
    failure=case if case in ("late_usb","no_light","lost_edge","crc","cable") else None
    raw=synthetic("observe",channel,motion=motion,problem=failure,cycles=1)
    start=raw["start_ns"]
    end=raw["end_ns"]
    events=[dict(e,ready_ns=e["ns"]+20_000) for e in raw["events"]]
    # The contact reference precedes the recorded edge. It is never given to the classifier.
    press=start+795_000_000
    release=start+1_596_000_000
    for t,bit in ((press,0),(release,1)):
        events.append(dict(kind="foil",level=bit,ns=t,ready_ns=t+20_000))
    events.sort(key=lambda e:e["ready_ns"])
    frames=[]
    def token(x,y,color="red",score=.93):
        if rng.random()<flip:color="red" if color=="white" else "white"
        px=max(165.,min(610.,x+rng.gauss(0.,noise)))
        yy=y+rng.gauss(0.,noise)
        low=-155.-285.*(px-165)/450.
        high=155.+205.*(px-165)/450.
        return dict(x_mm=px,y_left_mm=max(low,min(high,yy)),color=color,kind="rook",score=score)
    for j in range(46):
        t=.004+.05*j
        stamp=start+round(t*1.e9)
        if rng.random()<drop or case=="camera_gap" and .55<t<1.:continue
        x=180.5+max(0.,.8-t,t-1.6)*300.
        y={"seam":1.,"corner":145.,"half_B":-72.}.get(case,72.)
        candidates=[token(x,y,score=.42 if case=="low_score" else .93)]
        if case=="ambiguous":candidates=[token(x,30.),token(x,110.,"white")]
        if case=="stacked":candidates+=[token(x+74.5,72.,"white")]
        if case=="two_halves":candidates+=[token(x,-72.,"white")]
        if case=="wall":candidates=[]
        if case=="occluded" and .735<t<1.:candidates=[]
        if case=="changed" and .74<t<.79:candidates[0]["color"]="white"
        if case=="unseen_pair":
            candidates=[token(x,30.)]
            if not .58<t<1.4:candidates.append(token(x,110.,"white"))
        if case=="palette":candidates[0].update(palette_choice="white")
        if case=="slow":delay_ms=290
        frames.append(dict(active=True,seq=j,sensor_ns=stamp,received_ns=stamp+8_000_000,
            copied_ns=stamp+10_000_000,ready_ns=stamp+round(delay_ms*1e6),
            exposure_us=900.,candidates=candidates,level=None))
    name=case+"_"+str(seed)
    data=dict(schema=1,clock="CLOCK_BOOTTIME",source="synthetic",boot="FAKE",run_id=name,
        setup=cfg["setup"],heads=cfg,calibration_sha256=digest(cfg),fixture=fixture,
        camera=dict(readout_bound_ms=7.),start_ns=start,end_ns=end,
        reference_channel=channel,frames=frames,events=events,complete=True)
    expected={"wall":"non_piece","ambiguous":"ambiguous","unseen_pair":"ambiguous",
              "seam":"ambiguous","corner":"ambiguous"}.get(case,"red")
    labels=[dict(source="synthetic",run_id=name,channel=i,reference_ns=press,
                 expected=expected if i==channel else "white",
                 annotation_basis="foil" if i==channel else "synthetic") for i in active]
    return data,labels


def benchmark(keep=None):
    cv2.setNumThreads(1)
    cases={}
    for name in ("clear","stacked","half_B","two_halves","ambiguous","wall","unseen_pair",
                 "seam","corner","low_score","changed","palette","occluded","camera_gap",
                 "slow","weak","lost_edge","late_usb","crc","no_light","cable"):
        obj,labels=session(name)
        report=replay(obj,(350.,500.,0.),include_rows=False)
        cases[name]=dict(summary=report["summary"],
            outcome=evaluate(obj,report,labels)["counts"])
        if keep and name in ("clear","two_halves","ambiguous","camera_gap","late_usb"):
            folder=Path(keep)/name
            save(folder/"session.json",obj)
            save(folder/"report.json",replay(obj,(350.,500.,0.)))
            with (folder/"labels.csv").open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(labels[0]))
                w.writeheader();w.writerows(labels)
    rates=[]
    for label,kwargs in (("clean",{}),("xy_5mm",{"noise":5.}),
            ("xy_10mm",{"noise":10.}),("loss_25pct",{"drop":.25}),("loss_50pct",{"drop":.5}),
            ("flip_20pct",{"flip":.2}),("latency_90ms",{"delay_ms":90}),
            ("mix",dict(delay_ms=105,noise=6.,drop=.25,flip=.1))):
        row=dict(test=label,n=100,immediate=[0]*3,plus_150ms=[0]*3)
        for seed in range(row["n"]):
            obj,_=session(seed=seed,**kwargs)
            result=replay(obj,include_rows=False)
            edge=next(r for r in result["events"] if r["edge"]["pressed"])
            for key in ("immediate","plus_150ms"):
                row[key][("red","white",None).index(edge[key]["color"])]+=1
        rates.append(row)
    return dict(source="synthetic",motion_authorized=False,cases=cases,
                order=["correct","wrong","unknown"],sensitivity=rates)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--keep",type=Path)
    a=p.parse_args()
    if a.keep:a.keep.mkdir(exist_ok=False,parents=True)
    data=benchmark(a.keep)
    save(a.out,data)
    print(data["sensitivity"])
