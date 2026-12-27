"""Explicit Pi-only bench acquisition. This module has no controller interfaces."""
from __future__ import annotations
import argparse
from copy import copy,deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue,Full
import time
import math
import cv2

from .session import CLOCK,NAMES,save_image,write,audit,load


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def profile(view, sensor_id, meta, size, optics, focus):
    crop=list(map(int,meta["ScalerCrop"])) if "ScalerCrop" in meta else None
    if focus is not None:
        actual=float(meta.get("LensPosition",float("nan")))
        if not math.isfinite(actual) or abs(actual-focus)>.05:
            raise ValueError(f"{view}: no stable LensPosition, check manual focus and warmup")
    return dict(id=sensor_id,size=list(size),crop=crop,optics=optics,lens_position=focus)


def collect(camera,view,sensor_id,options,q,*,on_frame=None):
    events=[]
    ref=None
    sync=getattr(options,"sync",False)
    if sync: deadline=time.monotonic()+max(15.,180./options.fps)
    while len(events)<options.frames:
        i=len(events)
        request=camera.wait(camera.capture_request(wait=False),timeout=4.)
        try:
            received=now()
            meta=request.get_metadata()
            if sync and not meta.get("SyncReady",False):
                if events or time.monotonic()>deadline:
                    raise RuntimeError(f"{view}: SyncReady missing or lost")
                continue
            sensor=int(meta["SensorTimestamp"])  # mandatory, never substitute receipt
            frame=request.make_array("main")
            copied=now()
            seq=getattr(request.request,"sequence",None)
        finally:
            request.release()
        w,h=options.size
        if frame.shape!=(h,w,3) or frame.dtype.name!="uint8": raise ValueError("unexpected pixel format")
        current=profile(view,sensor_id,meta,options.size,options.optics,options.lens)
        if ref is None: ref=current
        if current!=ref: raise ValueError(f"{view}: dynamic crop or camera changed")
        e=dict(camera=view,sensor_ns=sensor,received_ns=received,copied_ns=copied,
               sequence=None if seq is None else int(seq),exposure_us=meta.get("ExposureTime"),
               frame_us=meta.get("FrameDuration"),lens=meta.get("LensPosition"),storage="sample_skip",
               sync_ready=bool(meta.get("SyncReady",False)),sync_timer_us=meta.get("SyncTimer"))
        if on_frame is not None:
            # Callback must copy retained pixels. It cannot edit the recording.
            pixels=frame.view()
            pixels.setflags(write=False)
            on_frame(dict(e),deepcopy(current),pixels)
        if i%options.save_every==0:
            name=f"{view}_{i:06}.png"
            try: q.put_nowait((name,frame))
            except Full: e["storage"]="writer_full"
            else: e.update(storage="saved",image=name)
        events.append(e)
    return ref,events


def spool(dst,q):
    while True:
        item=q.get()
        if item is None: return
        name,frame=item
        save_image(dst/name,frame)


def parse_views(items):
    result={}
    for v in items:
        name,num=v.split(":")
        i=int(num)
        if name not in NAMES or name in result or i in result.values() or i<0:
            raise ValueError("Use distinct view names and camera indices")
        result[name]=i
    if not 1<=len(result)<=2: raise ValueError("one or two cameras on the same Pi")
    return result


def stream_options(args,views):
    if getattr(args,"sync",False) and set(views)!={"front","near"}:
        raise ValueError("libcamera sync requires front + near")
    override=getattr(args,"near_lens",None)
    if override is not None and ("near" not in views or not 0<=override<=32):
        raise ValueError("invalid --near-lens")
    result={k:copy(args) for k in views}
    if override is not None: result["near"].lens=override
    return result


def acquire(args,*,on_frame=None,on_ready=None):
    if not args.pi: raise ValueError("Pi capture requires explicit --pi")
    if not (1<=args.fps<=120 and 1<=args.frames<=18000 and args.save_every>0 and
            args.warmup>=1 and min(args.size)>=32 and args.optics.strip()):
        raise ValueError("invalid capture settings")
    if args.lens is not None and not 0<=args.lens<=32: raise ValueError("focus")
    views=parse_views(args.views)
    options=stream_options(args,views)
    sync=getattr(args,"sync",False)
    from picamera2 import Picamera2
    from libcamera import controls
    cv2.setNumThreads(1)
    available=Picamera2.global_camera_info()
    if max(views.values())>=len(available) or len({available[i]["Id"] for i in views.values()})!=len(views):
        raise ValueError("camera missing or repeated")
    period=round(1e6/args.fps)
    args.folder.mkdir(parents=True,exist_ok=False)
    streams={}
    settings={}
    with ExitStack() as cleanup:
        for name,i in views.items():
            cam=Picamera2(i)
            cleanup.callback(cam.close)
            ctrl={"FrameDurationLimits":(period,period)}
            if sync:
                if "SyncMode" not in cam.camera_controls:
                    raise RuntimeError(f"{name}: no libcamera SyncMode support")
                modes=controls.rpi.SyncModeEnum
                ctrl["SyncMode"]=modes.Server if name=="front" else modes.Client
            lens=options[name].lens
            if "AfMode" in cam.camera_controls:
                if lens is None: raise ValueError("AF camera requires explicit --lens in dioptres")
                ctrl.update(AfMode=controls.AfModeEnum.Manual,LensPosition=lens)
            elif lens is not None:
                raise ValueError("fixed-focus lens must omit --lens")
            cfg=cam.create_video_configuration(main=dict(format="RGB888",size=tuple(args.size)),
                    buffer_count=4,queue=False,controls=ctrl)
            cam.configure(cfg)
            main=cam.camera_configuration()["main"]
            if tuple(main["size"])!=tuple(args.size) or main["format"]!="RGB888":
                raise ValueError("driver adjusted format or size")
            streams[name]=cam
            settings[name]=dict(index=i,id=available[i]["Id"],model=available[i].get("Model"))
        # Include warmup in the clock epoch to avoid assigning a queued frame
        # a negative exposure time. --frames counts only logged acquisitions.
        origin=now()
        for name in (("near","front") if sync else streams):
            cam=streams[name]
            cam.start()
            cleanup.callback(cam.stop)
        time.sleep(args.warmup)
        if on_ready is not None:
            on_ready()
        q=Queue(maxsize=4)
        with ThreadPoolExecutor(max_workers=len(streams)+1) as pool:
            writer=pool.submit(spool,args.folder,q)
            try:
                tasks={name:pool.submit(collect,cam,name,settings[name]["id"],options[name],q,on_frame=on_frame)
                       for name,cam in streams.items()}
                results={k:v.result() for k,v in tasks.items()}
            finally:
                while not writer.done():
                    try:
                        q.put(None,timeout=.2)
                        break
                    except Full: pass
                writer.result()
    session=dict(schema=1,source="pi",clock=CLOCK,origin_ns=origin,period_ns=period*1000,
                 sync_mode="libcamera" if sync else "off",
                 settings=settings,save_every=args.save_every,profiles={k:r[0] for k,r in results.items()},
                 events=[e for _,events in results.values() for e in events])
    write(args.folder/"session.json",session)
    report=audit(load(args.folder))
    write(args.folder/"audit.json",report)
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--pi",action="store_true",required=True)
    parser.add_argument("--views",nargs="+",default=["front:0","rear:1"])
    parser.add_argument("--optics",required=True,help="physical setup label, e.g. plateA-cover1")
    parser.add_argument("--lens",type=float,help="manual focus in dioptres, mandatory for autofocus cameras")
    parser.add_argument("--near-lens",type=float,help="override manual focus for the near D54 camera only")
    parser.add_argument("--sync",action="store_true",help="front + near only: opt into libcamera software phase synchronisation (broadcasts timing)")
    parser.add_argument("--size",type=int,nargs=2,default=(1920,1080))
    parser.add_argument("--fps",type=float,default=20.)
    parser.add_argument("--warmup",type=float,default=2.)
    parser.add_argument("--frames",type=int,default=600)
    parser.add_argument("--save-every",type=int,default=20)
    acquire(parser.parse_args())
