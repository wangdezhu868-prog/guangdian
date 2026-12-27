"""Artificial timing/rotation/calibration trials. No action, GPIO or hardware access."""
from __future__ import annotations
from pathlib import Path
from functools import reduce
from operator import xor
import argparse,struct,tempfile,math
import numpy as np
from hardware_v3.stop.log import Recorder,CLOCK
from . import capture,ingest,geometry,audit
from .fit import calibrate
from .wall import wall_fix

BASE=200_000_000_000
DELAY={"external":.0135,"stock":.029}
SCALE=1.019


def motion(t,train=False):
    """Smooth bidirectional sweeps and stop-start lateral disturbances."""
    u=np.maximum(0.,np.asarray(t)-2.8)
    if train:
        return (1-np.exp(-u*2))*(8*np.sin(u*2.1)+3*np.sin(u*4.6)+.8*np.sin(u*8.))
    return (1-np.exp(-u*2))*(.82*np.sin(1.4*u)+.45*np.sin(3.2*u)+.65*np.sin(.37*u)+.025*u)


def rate(t,train=False):
    return (motion(t+.0001,train)-motion(t-.0001,train))/.0002


def wire(wheel_cw_dps,z_raw,disabled=False):
    packet=struct.pack(">BB9hH",0x7b,int(disabled),0,0,-round(math.radians(wheel_cw_dps)*1000),
                       0,0,16384,0,0,0 if disabled else z_raw,12100)
    return packet+bytes((reduce(xor,packet),0x7d))


def fixture(folder,run,*,seed=22,role="validation",imu="external",issue="mixed",length=30.):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    generator=np.random.default_rng(seed)
    cal=role=="calibration"
    meta=dict(source="synthetic",run_id=run,boot="SYNTHETIC-BODY",clock=CLOCK)
    cfg=dict(source=meta["source"],role=role,run_id=run,device_id="mock-imu-01",face="L",
             setup_id="mock-board-upright",imu=imu,body="body.jsonl",reference="reference.csv",
             max_sync_ms=4.,reference_yaw_error_deg=.08,seed_yaw_cw_deg=0.,quiet_s=2.)
    def ts(t):return BASE+int(round(t*1.e9))
    def sensor(t):
        drift=0. if cal else .16*np.clip((t-3)/16,0.,1.)
        return float(rate(t,cal)/SCALE+.24+drift+generator.normal(0,.046))
    with Recorder(folder/cfg["body"],run,source="synthetic") as log:
        log.segment(ts(2.),ts(length-.1))
        for i,t in enumerate(np.arange(0,length,.05)):
            slip=(1.8 if not cal and 5<t<12 else 0.)
            w=float(rate(t,cal)+slip+generator.normal(0,.21))
            flag=imu=="external" or issue=="disabled"
            packet=wire(w,round(-sensor(t)/ingest.D_SCALE),flag)
            log.feedback(ts(t+DELAY["stock"]+generator.normal(0,.0017)),packet)
    if imu=="external":
        cfg["external"]="imu.jsonl"
        h=dict(**meta,schema=1,kind="header",device_id=cfg["device_id"],sensor=capture.SENSOR,
               scale_dps=capture.SENSITIVITY_DPS)
        with (folder/cfg["external"]).open("x",encoding="utf8") as fp:
            capture.line(fp,h)
            count=0
            for t in np.arange(0,length,1./104):
                if issue=="gap" and 14.<t<14.24:continue
                w=round(-sensor(t)/capture.SENSITIVITY_DPS)
                ready=ts(t+DELAY["external"]+generator.normal(0,.00045))
                capture.line(fp,dict(kind="imu",ready_ns=ready,read_ns=ready-660_000,
                                    gyro=[0,0,w],accel=[0,0,16384]))
                count+=1
            capture.line(fp,dict(kind="end",events=count,clean=True))
    else:cfg["verified_firmware"]=ingest.D_GMR
    ref=[]
    for t in np.arange(-.25,length+.25,1/60):
        if issue=="blind" and 13<t<16:continue
        a=float(motion(t,cal)+generator.normal(0,.023))
        ref.append(dict(**meta,sample_ns=ts(t),uncertainty_ns=550000,x_mm=500,y_mm=400,
                        yaw_cw_deg=a,role="reference_only"))
    ingest.table(folder/cfg["reference"],ref)
    if not cal and issue!="no_fix":
        fixes=[]
        for i,t in enumerate(np.arange(2.6,length-.4,.50)):
            if issue=="blackout" and 6<t<24:continue
            yaw=motion(t)+generator.normal(0,.05)
            if issue=="mixed" and i%12==5:yaw+=8.5
            a=np.deg2rad(yaw)
            direction=np.array([np.cos(a),np.sin(a)])
            points=np.linspace(-400.,400.,50)[:,None]*direction+[30.,500.]
            points+=generator.normal(0,.6,size=points.shape)
            delay=.37 if issue=="mixed" and i%8==2 else .094
            fixes.append(wall_fix(meta,sample_ns=ts(t),ready_ns=ts(t+delay),xy_forward_left_mm=points,
                heading_seed_cw_deg=0.,origin="onboard_wall_line",sigma_floor_deg=.14,orthogonal_wall_confirmed=True))
        cfg["fixes"]="fixes.csv"
        ingest.table(folder/cfg["fixes"],fixes)
    ingest.write(folder/"run.json",cfg)
    return folder/"run.json"


def run(root,repeats=8):
    root=Path(root)
    root.mkdir(exist_ok=False,parents=True)
    summary=dict(source="synthetic",scale_sim=SCALE,delay_sim_ms={k:v*1000 for k,v in DELAY.items()},
                 validation_s=30.,cases={},n_per_repeat=repeats)
    comparisons=[]
    for sensor in ("external","stock"):
        base=root/sensor
        cfg=fixture(base/"train",sensor+"-cal",role="calibration",imu=sensor,seed=10)
        model=calibrate(ingest.load(cfg))
        ingest.write(base/"model.json",model)
        reports={}
        for issue in ("mixed","no_fix","blackout","blind","gap","disabled"):
            if issue=="gap" and sensor=="stock" or issue=="disabled" and sensor=="external":continue
            cfg=fixture(base/issue,sensor+"-"+issue,imu=sensor,issue=issue)
            if issue=="disabled":
                try:ingest.load(cfg)
                except ValueError as e:
                    if "Flag_Stop" not in str(e):raise
                    reports[issue]=dict(reject=str(e))
                    continue
                raise AssertionError("disabled Z accepted")
            report,rows=audit.evaluate(ingest.load(cfg),model)
            if issue=="mixed":ingest.table(base/"mixed"/"trace.csv",rows)
            reports[issue]=report
            error=report["fused_error_at_estimated_sample_deg"]
            print(sensor,issue,"P95",round(error["abs_p95"],4),report["data_quality_reject"])
        summary["cases"][sensor]=dict(fit=model,validation=reports)
        for seed in range(repeats):
            with tempfile.TemporaryDirectory() as tmp:
                cfg=fixture(Path(tmp)/"probe",sensor+"-stress-"+str(seed),seed=100+seed,imu=sensor)
                report,_=audit.evaluate(ingest.load(cfg),model)
                comparisons.append(dict(imu=sensor,seed=100+seed,
                    frozen_deg=report["frozen_seed_error_deg"]["abs_p95"],
                    gyro_deg=report["zero_corrected_gyro_error_deg"]["abs_p95"],
                    fused_deg=report["fused_error_at_estimated_sample_deg"]["abs_p95"],
                    when_read_deg=report["fused_error_when_read_deg"]["abs_p95"]))
    ingest.write(root/"synthetic.json",summary)
    ingest.table(root/"stress.csv",comparisons)
    angles=(-5.,-3.5,-2.,-1.,-.5,-.1,0.,.1,.5,1.,2.,3.5,5.)
    ingest.table(root/"geometry.csv",[geometry.transport(d,tangent_mm=t) for d in angles for t in (-145.,0.,145.)])
    ingest.table(root/"gap100.csv",[geometry.shell_error(d) for d in angles])
    ingest.table(root/"sonar.csv",geometry.ultrasonic())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=8)
    args=p.parse_args()
    run(args.out,args.repeats)
