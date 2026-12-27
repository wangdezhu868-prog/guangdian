"""Passive loaders for stop sessions, optical references and optional onboard wall fixes."""
from __future__ import annotations
import csv,json,math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from hardware_v3.stop import log
from hardware_v3.stop.log import CLOCK,check,stamp
from hardware_v3.stop.sync import ClockMap
from hardware_v3.stop.overhead import extract
from .capture import SENSOR,SENSITIVITY_DPS

D_GMR="GMR_D_20230421"
D_SCALE=math.degrees(.00026644)
ROOT=Path(__file__).resolve().parent


def finite(value):
    r=float(value)
    check(math.isfinite(r),"nonfinite number")
    return r


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,x):
    with Path(path).open("x",encoding="utf8") as fp:
        json.dump(x,fp,ensure_ascii=False,indent=2,allow_nan=False)
        fp.write("\n")


def table(path,records):
    with Path(path).open("x",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def load_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def aligned(meta,obj):
    check(all(meta[k]==obj[k] for k in ("run_id","source","boot","clock")),"boot, timebase, source or run mismatch")


def header(obj):
    check(obj["clock"]==CLOCK and obj["source"] in ("pi","synthetic") and
          all(type(obj[k]) is str and obj[k].strip() for k in ("run_id","boot")),"session header")
    return {k:obj[k] for k in ("clock","source","boot","run_id")}


def independent(path):
    with Path(path).open(encoding="utf8") as fp:
        h,*rows,end=[json.loads(line) for line in fp]
    header(h)
    check(h["kind"]=="header" and h["schema"]==1 and h["sensor"]==SENSOR and h["device_id"].strip()
          and h["scale_dps"]==SENSITIVITY_DPS,"external IMU profile")
    check(end==dict(kind="end",events=len(rows),clean=True),"incomplete external IMU log")
    times=[]
    raw=[]
    acc=[]
    begin=[]
    for r in rows:
        start,t=stamp(r["read_ns"]),stamp(r["ready_ns"])
        check(r["kind"]=="imu" and start<=t and (not times or times[-1]<start),"IMU order")
        check(len(r["gyro"])==len(r["accel"])==3 and all(type(x) is int and -32768<=x<=32767
                       for x in r["gyro"]+r["accel"]),"IMU raw payload")
        raw.append(r["gyro"]);acc.append(r["accel"])
        begin.append(start);times.append(t)
    check(len(times)>=200,"short IMU log")
    g=np.asarray(raw,float)
    a=np.asarray(acc,float)*.000061
    check(np.max(abs(g))<32600,"gyro saturation")
    check(np.max(np.asarray(times)-begin)<10_000_000,"excessive I2C burst time")
    check(np.percentile(abs(g[:,:2])*SENSITIVITY_DPS,99)<8.,"excess roll/pitch motion for planar model")
    return h,np.asarray(times),-g[:,2]*SENSITIVITY_DPS,a


def chassis(path):
    # The authoritative decoder rejects malformed, reordered, stale logs.
    meta,s=log.load(path)
    header(meta)
    f=s["feedback"]
    t=np.asarray([r["received_ns"] for r in f],dtype=np.int64)
    gyro=np.array([np.nan if r["state"].disabled else -D_SCALE*r["state"].gyro_raw[2] for r in f])
    wheel=np.array([-math.degrees(r["state"].ccw) for r in f])
    return meta,s,t,gyro,wheel


def optical(meta,light,raw,lens,settings):
    check(settings["run_id"]==meta["run_id"] and settings["source"]==meta["source"],"settings/run")
    ref=extract(raw,lens,settings)
    cmap=ClockMap(meta,ref,light,settings["sync"])
    rows=[]
    for row in ref["events"]:
        t=stamp(row["sensor_ns"])+round(500*finite(row["exposure_us"]))
        if row["own"] is None:continue
        if cmap.bounds is not None and not cmap.bounds[0]<=t<=cmap.bounds[1]:continue
        sample,u=cmap.map(t)
        x,y,a=map(finite,row["own"])
        rows.append(dict(**header(meta),sample_ns=sample,uncertainty_ns=u+math.ceil(row["exposure_us"]*500),
                    x_mm=x,y_mm=y,yaw_cw_deg=a,role="reference_only"))
    check(len(rows)>10,"insufficient visible overhead frames")
    return rows,dict(sync=cmap.report,overhead=ref["summary"])


def reference(meta,rows,limit_ms):
    t=[]
    yaw=[]
    uncertainty=[]
    for r in rows:
        aligned(meta,r)
        check(r["role"]=="reference_only","bench reference is never a filter input")
        stamp_ns=stamp(int(r["sample_ns"]))
        check(not t or stamp_ns>t[-1],"reference order")
        t.append(stamp_ns)
        yaw.append(finite(r["yaw_cw_deg"]))
        uncertainty.append(stamp(int(r["uncertainty_ns"]))/1e6)
    check(len(t)>10 and 0<=max(uncertainty)<=limit_ms,"clock uncertainty or missing reference")
    return np.asarray(t),np.rad2deg(np.unwrap(np.deg2rad(yaw))),float(max(uncertainty))


def absolute(meta,rows):
    seen=set()
    fixes=[]
    for r in rows:
        aligned(meta,r)
        check(r["origin"] in ("onboard_wall_line","onboard_lidar_lines"),"external reference/unknown fix forbidden")
        t,ready=stamp(int(r["sample_ns"])),stamp(int(r["ready_ns"]))
        check(t<=ready and (not fixes or ready>=fixes[-1][1]) and t not in seen,"fix order or duplicate")
        sd=finite(r["sigma_deg"])
        check(.02<=sd<=5.,"fix uncertainty")
        fixes.append((t,ready,finite(r["yaw_cw_deg"]),sd))
        seen.add(t)
    return fixes


@dataclass
class Trace:
    meta:dict
    config:dict
    profile:dict
    ready:np.ndarray
    rate:np.ndarray
    truth_t:np.ndarray
    truth:np.ndarray
    uncertainty_ms:float
    wheel_t:np.ndarray
    wheel:np.ndarray
    fixes:list
    diagnostic:dict


def load(path,*,jig_only=False):
    path=Path(path)
    c=read(path)
    def file(k):return path.parent/c[k]
    check(c["source"] in ("pi","synthetic") and c["face"] in tuple("FLBR") and
          c["role"] in ("calibration","validation"),"configuration")
    check(c["device_id"].strip() and c["setup_id"].strip() and c["run_id"].strip(),"required IDs")
    check(1.5<=finite(c["quiet_s"])<=60 and 0<finite(c["max_sync_ms"])<=50 and
          0<finite(c["reference_yaw_error_deg"])<=5 and -360<=finite(c["seed_yaw_cw_deg"])<=360,
          "missing initial yaw or quality bound")
    meta=None
    diagnostic={}
    wheel_t=np.empty(0,dtype=np.int64)
    wheel=np.empty(0)
    lights=[]
    if c.get("body"):
        m,s,wt,gyro,wr=chassis(file("body"))
        meta=header(m)
        lights=s["light"]
        wheel_t, wheel=wt,wr
        diagnostic.update(feedback_n=len(wt),disabled_z_invalid_n=int(np.isnan(gyro).sum()))
    if c["imu"]=="external":
        h,t,y,a=independent(file("external"))
        if meta is not None:aligned(meta,h)
        meta=header(h)
        check(c["device_id"]==h["device_id"],"wrong external device")
        profile=SENSOR
        mask=t<=t[0]+round(c["quiet_s"]*1e9)
        v=np.median(a[mask],axis=0)
        check(.90<=v[2]<=1.1 and np.linalg.norm(v[:2])<=.06,"board must be horizontal and Z-up")
        diagnostic["static_g_xyz"]=v.tolist()
    elif c["imu"]=="stock":
        check(meta and len(wheel_t)>35 and c.get("verified_firmware")==D_GMR,"verify specific D firmware")
        check(np.isfinite(gyro).all(),"Flag_Stop clamps gyro Z to 0; do not use disabled gyro data")
        check(abs(gyro).max()<495,"D gyro saturation")
        profile=D_GMR
        t,y=wheel_t,gyro
    else:raise ValueError("unknown IMU")
    check(c["source"]==meta["source"] and c["run_id"]==meta["run_id"],"config/run mismatch")
    if jig_only:
        check(c["role"]=="validation","jig-only run cannot fit")
        rt,angle,u=np.empty(0,np.int64),np.empty(0),0.
    else:
        check(bool(c.get("reference"))!=bool(c.get("overhead")),"select exactly one reference stream")
        if c.get("overhead"):
            rows,info=optical(meta,lights,read(file("overhead")),read(file("lens")),read(file("settings")))
            diagnostic.update(info)
        else:rows=load_rows(file("reference"))
        rt,angle,u=reference(meta,rows,c["max_sync_ms"])
    fixes=absolute(meta,load_rows(file("fixes"))) if c.get("fixes") else []
    signature=dict(imu=profile,device_id=c["device_id"],setup_id=c["setup_id"],source=c["source"])
    return Trace(meta,c,signature,t,y,rt,angle,u,wheel_t,wheel,fixes,diagnostic)
