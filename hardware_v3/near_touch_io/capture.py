"""Stationary or hand-slid D54 + optical gate fixture, using the same Pi clock.

The single process never opens a motor port. The Pico stream is read-only.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
import cv2
from hardware_v3.field.record import profile
from hardware_v3.field.session import save_image
from hardware_v3.stop.log import brightness,boot_id
from hardware_v3.touch_io.capture import passive,now
from hardware_v3.touch_io.calibrate import read,save,digest
from hardware_v3.touch_io.reader import require
from .camera import Near
from .heads import Fixture,checked


def optical(options,cfg,stop,started):
    parser=Fixture(cfg)
    out=[]
    with passive(options.device,options.chip,options.sync_line,options.foil_line) as poll:
        started.set()
        while not stop.is_set():
            for e in poll(.006):
                row=parser.feed(e)
                # On replay the CPU completion stamp and the exact raw line are retained.
                e["ready_ns"]=now()
                if row is not None:
                    e["stream_reason"]=row["reason"]
                out.append(e)
    return out


def frame(request,args,model,pi_id,lens,index,active,clock=now):
    try:
        received=clock()
        meta=request.get_metadata()
        sequence=int(request.request.sequence)
        sensor=int(meta["SensorTimestamp"])
        raw=request.make_array("main")
        copied=clock()
    finally: request.release()
    p=lens["profile"]
    require(profile("near",pi_id,meta,model.size,p["optics"],p["lens_position"])==p,
            "changed crop or lens position")
    exposure=float(meta["ExposureTime"])
    level=brightness(raw,args.light_roi) if args.light_roi else None
    run=active and sensor>=active[0] and sensor<=active[1]
    points=model.detect(raw) if run else []
    ready=clock()
    saved=None
    if run and args.save_every and index%args.save_every==0:
        saved=f"near_{sequence:09d}.png"
        save_image(args.folder/saved,raw)
    return dict(seq=sequence,sensor_ns=sensor,received_ns=received,copied_ns=copied,
                ready_ns=ready,exposure_us=exposure,candidates=points,
                active=bool(run),level=level,raw_image=saved)


def record(a):
    require(a.pi and a.motor_power_isolated and a.run_id.strip() and
            .5<=a.seconds<=120 and 3<=a.padding<=30 and 0<a.fps<=60 and
            0<a.exposure_us<1e6/a.fps and a.gain>0 and a.save_every>=0 and
            0<a.readout_bound_ms<=150,"bench parameters")
    require((a.foil_line is None)==(a.reference_channel is None),"foil and its channel together")
    cv2.setNumThreads(1)
    cfg=read(a.heads)
    heads=checked(cfg)
    require(cfg["source"]=="pi" and cfg["setup"]==a.setup,"wrong rig")
    require(a.reference_channel is None or a.reference_channel in heads,"uninstrumented foil")
    lens,plane=read(a.lens),read(a.plane)
    model=Near(lens,plane)
    from picamera2 import Picamera2
    from libcamera import controls
    info=Picamera2.global_camera_info()[a.camera]
    require(info["Id"]==lens["profile"]["id"],"wrong near sensor")
    cam=Picamera2(a.camera)
    done,started=threading.Event(),threading.Event()
    try:
        period=round(1e6/a.fps)
        ctrl=dict(FrameDurationLimits=(period,period),AeEnable=False,ExposureTime=a.exposure_us,
                  AnalogueGain=a.gain)
        if "AfMode" in cam.camera_controls:
            focus=lens["profile"]["lens_position"]
            require(focus is not None,"manual focus required")
            ctrl.update(AfMode=controls.AfModeEnum.Manual,LensPosition=focus)
        cam.configure(cam.create_video_configuration(
            main=dict(format="RGB888",size=model.size),queue=False,controls=ctrl))
        main=cam.camera_configuration()["main"]
        require(main["format"]=="RGB888" and tuple(main["size"])==model.size,"driver format")
        a.folder.mkdir(parents=True,exist_ok=False)
        cam.start()
        time.sleep(2.)
        frames=[]
        with ThreadPoolExecutor(max_workers=1) as pool:
            thread=pool.submit(optical,a,cfg,done,started)
            try:
                if not started.wait(timeout=3.):
                    if thread.done():thread.result()
                    raise RuntimeError("Pico not ready")
                start=now()+round(a.padding*1.e9)
                end=start+round(a.seconds*1.e9)
                print("PREPARE, KEEP UNLOADED",flush=True)
                phase=0
                while now()<=end+round(a.padding*1.e9):
                    if thread.done():
                        thread.result()
                        raise RuntimeError("Pico disconnected")
                    if phase==0 and now()>=start:
                        print("BEGIN, HAND ONLY",flush=True)
                        phase=1
                    if phase==1 and now()>=end:
                        print("END, KEEP UNLOADED",flush=True)
                        phase=2
                    req=cam.wait(cam.capture_request(wait=False),timeout=4.)
                    frames.append(frame(req,a,model,info["Id"],lens,len(frames),(start,end)))
            finally:done.set()
            events=thread.result()
    finally:cam.close()
    data=dict(schema=1,clock="CLOCK_BOOTTIME",source="pi",boot=boot_id(),run_id=a.run_id,
        setup=cfg["setup"],fixture=a.fixture,heads=cfg,calibration_sha256=digest(cfg),
        camera=dict(lens=lens,plane=plane,network_sha256=model.model,readout_bound_ms=a.readout_bound_ms,
                    light_roi=a.light_roi),start_ns=start,end_ns=end,reference_channel=a.reference_channel,
        frames=frames,events=events,complete=True)
    save(a.folder/"session.json",data)
    print(a.folder,len(frames),"frames",len(events),"Pico and reference events")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--pi",action="store_true",required=True)
    p.add_argument("--motor-power-isolated",action="store_true",required=True)
    for key in ("heads","device","chip","lens","plane"):p.add_argument("--"+key,type=Path,required=True)
    for key in ("setup","run-id"):p.add_argument("--"+key,required=True)
    p.add_argument("--fixture",required=True,choices=("static","sliding"))
    p.add_argument("--sync-line",required=True,type=int)
    p.add_argument("--foil-line",type=int)
    p.add_argument("--reference-channel",type=int)
    p.add_argument("--readout-bound-ms",type=float,required=True)
    p.add_argument("--light-roi",type=int,nargs=4)
    p.add_argument("--camera",type=int,required=True)
    p.add_argument("--fps",type=float,default=20.)
    p.add_argument("--seconds",type=float,default=12.)
    p.add_argument("--padding",type=float,default=5.)
    p.add_argument("--gain",type=float,required=True)
    p.add_argument("--exposure-us",type=int,required=True)
    p.add_argument("--save-every",type=int,default=0)
    record(p.parse_args())
