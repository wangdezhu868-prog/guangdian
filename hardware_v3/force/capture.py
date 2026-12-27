"""Pi bench logger. Explicit --pi required. The camera is optional."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from pathlib import Path
import time
from types import SimpleNamespace
from hardware_v3.field.session import CLOCK,write,read


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def configure(adc):
    # The SparkFun begin() sequence performs analog front end calibration.
    if not adc.begin():
        raise RuntimeError("NAU7802 power-up or AFE calibration failed")
    power,ctrl1,ctrl2=(int(adc.get_register(k)) for k in (0,1,2))
    # Internal LDO, analog + digital power up, power ready. CTRL1 LDO=100,
    # PGA=111. CTRL2 CHS=0, CRS=011, CAL_ERROR and CALS both zero.
    if power&0x8e!=0x8e or ctrl1&0x3f!=0x27 or ctrl2&0xfc!=0x30:
        raise RuntimeError(f"NAU7802 config mismatch {power:#x} {ctrl1:#x} {ctrl2:#x}")
    return dict(adc="SEN-15242",address=42,sps=80,gain=128,channel=1,ldo_target_v=3.3,
                ctrl1=ctrl1,ctrl2=ctrl2)


def collect(adc,seconds,stop=None,*,clock=now,pause=time.sleep,monitor=None):
    """Store raw codes. A row spans last known not-ready through read completion.

    If ready was already high upon entry, the first code is discarded. A null
    lower bound denotes a missing poll edge, not a simultaneous conversion.
    """
    start=clock()
    last=start
    last_low=None
    rows=[]
    if adc.available(): adc.get_reading()
    while clock()-start<seconds*1e9 and (stop is None or not stop.done()):
        before=clock()
        if before-last>250_000_000:
            raise TimeoutError("NAU7802 not ready within 250 ms")
        if not adc.available():
            last_low=before
            pause(.0008)
            continue
        high=clock()
        value=int(adc.get_reading())
        last=clock()
        if not -(1<<23)<value<(1<<23)-1:
            raise ValueError("ADC saturated or unexpected signed code")
        rows.append([last_low,high,last,value])
        if monitor: monitor(last,value)
        last_low=None
    return rows


def meter(meta,cal,empty,emit=print):
    """Advisory display only. No actuator command and no safety function."""
    from .analysis import profile,stable
    if profile(meta)!=cal["profile"] or abs(meta["excitation_v"]-cal["excitation_v"])>.05:
        raise ValueError("check calibration identity and measured excitation")
    origin,width=stable(empty)
    slope=cal["counts_per_n"]
    span=meta["span_n"]
    if not math.isfinite(slope) or abs(slope)*span<=100 or width/abs(slope)>=.015*span:
        raise ValueError("check unloaded zero and calibration")
    previous=None
    def update(ns,value):
        nonlocal previous
        force=(value-origin)/slope
        if force>span or force<-.03*span:
            emit("RELEASE LOAD NOW. Out of test range. Run invalid.",flush=True)
            raise ValueError("outside calibrated range or reversed")
        if previous is None or ns-previous>=250_000_000:
            cue="   RELEASE LOAD" if force>=.75*span else ""
            emit(f"Approx. {force:+.3f} N{cue}",flush=True)
            previous=ns
    return update


def power_gate(setpoint):
    if not math.isfinite(setpoint) or not 3.0<=setpoint<=3.4:
        raise ValueError("bridge excitation outside expected 3.0..3.4 V range")
    return setpoint


def capture(args):
    if not args.pi: raise ValueError("explicit --pi required")
    if (not args.fixture.strip() or not 2.<=args.seconds<=120. or not .2<=args.span_n<=4.):
        raise ValueError("check run duration, fixture and test span")
    if (args.action=="run") != (args.cal is not None):
        raise ValueError("supply --cal only for run, where it is required")
    if args.camera is not None and (args.action!="run" or not args.optics):
        raise ValueError("camera runs require --optics and run action")
    if args.mode=="hand_sled" and args.action=="run" and args.camera is None:
        raise ValueError("hand_sled requires the fixed overhead camera")
    # Deliberately defer all hardware imports. This code drives no actuators.
    import qwiic_nau7802
    args.folder.mkdir(parents=True,exist_ok=False)
    adc=qwiic_nau7802.QwiicNAU7802()
    config=configure(adc)
    print("AFE ready. Verify E+ to E- at the insulated measurement points.")
    voltage=power_gate(float(input("Measured bridge excitation [V]: ")))
    time.sleep(2.)
    collect(adc,.5)
    meta=dict(schema=1,source="pi",clock=CLOCK,mode=args.mode,fixture=args.fixture,
              adc=config,excitation_v=voltage,span_n=args.span_n,
              boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest())
    if args.action=="calibrate":
        stages=[]
        for usage,ratio in CAL_STEPS:
            value=ratio*args.span_n
            input(f"Apply {value*1000/9.80665:.2f} g after tray tare ({value:.4f} N), hold steady, Enter. ")
            collect(adc,.65)
            samples=collect(adc,1.5)
            stages.append(dict(usage=usage,force_n=value,rows=samples))
            print(f"captured {len(samples)} raw samples")
        write(args.folder/"stages.json",dict(meta,stages=stages))
        return
    input("Remove all external load, keep the cell fixed, then press Enter. ")
    collect(adc,.65)
    empty=collect(adc,1.5)
    monitor=meter(meta,read(args.cal),empty)
    meta["cal_sha256"]=sha256(args.cal.read_bytes()).hexdigest()
    input("Press Enter to start. Wait for the camera warm-up cue before pushing. ")
    if args.camera is None:
        print("Manual run now",flush=True)
        rows=collect(adc,args.seconds,monitor=monitor)
        camera_hash=None
    else:
        from hardware_v3.field.record import acquire
        v=SimpleNamespace(pi=True,folder=args.folder/"camera",views=[f"front:{args.camera}"],
          optics=args.optics,size=tuple(args.size),fps=20.,frames=round(args.seconds*20.),
          save_every=1,warmup=2.,lens=args.lens)
        with ThreadPoolExecutor(max_workers=1) as pool:
            job=pool.submit(acquire,v)
            first=collect(adc,3.,job,monitor=monitor)
            print("Manual run now, keep target in view",flush=True)
            rows=first+collect(adc,args.seconds+20.,job,monitor=monitor)
            if not job.done(): raise TimeoutError("camera session overran capture budget")
            job.result()
        camera_hash=sha256((v.folder/"session.json").read_bytes()).hexdigest()
    input("Return to unloaded horizontal setup, then press Enter to check drift. ")
    collect(adc,.65)
    final=collect(adc,1.5)
    clear=input("Did the hard stop stay CLEAR for the entire run? Type CLEAR only if verified: ")
    write(args.folder/"run.json",dict(meta,empty=empty,rows=rows,final=final,
          stop_clear=clear.strip()=="CLEAR",camera_sha256=camera_hash))


# Fit on the ascending ramp. Validate at a new load, repeat two points on
# the descent, then check return to zero. Units are force applied at the face.
CAL_STEPS=(("fit",0.),("fit",.125),("fit",.25),("fit",.5),("fit",1.),
           ("check",.75),("check",.5),("check",.25),("check",.125),("check",0.))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("calibrate","run"))
    p.add_argument("folder",type=Path)
    p.add_argument("--pi",action="store_true",required=True)
    p.add_argument("--fixture",required=True,help="identifier for this sensor, mechanical stack and load line")
    p.add_argument("--cal",type=Path,help="calibration file required for trials")
    p.add_argument("--mode",choices=["fixed_stop","hand_sled"],required=True)
    p.add_argument("--span-n",type=float,default=.4*9.80665)
    p.add_argument("--seconds",type=float,default=10.)
    p.add_argument("--camera",type=int,help="fixed overhead camera index on this Pi")
    p.add_argument("--optics",help="same physical setup name as the lens calibration")
    p.add_argument("--lens",type=float)
    p.add_argument("--size",type=int,nargs=2,default=(1280,720))
    capture(p.parse_args())
