"""Explicit, isolated overhead Pi recording. No commands are sent to either vehicle."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import shutil
import time
import numpy as np
import cv2

from hardware_v3.field.session import read,write
from hardware_v3.field.record import profile
from hardware_v3.field.calibrate import rectify_pixels
from .log import check,ns,boot_id,brightness,CLOCK
from .overhead import detector,detect,lens_hash


def corners(gray,det,lens):
    ids=detect(gray,det)
    if not ids: return {}
    all_uv=rectify_pixels(lens,list(ids.values())).reshape(-1,4,2)
    return {k:q.tolist() for k,q in zip(ids,all_uv)}


def luma_copy(frame,w,h):
    # A contiguous slice may still alias a libcamera buffer after request.release().
    gray=frame[:h,:w].copy(order="C")
    check(gray.dtype==np.uint8 and gray.shape==(h,w),"unexpected luma frame")
    return gray


def record(args):
    check(args.pi,"explicit --pi required")
    check(not args.out.exists(),"output exists")
    lens=read(args.lens)
    check(lens["source"]=="pi" and not lens["reject"] and lens["profile"]["lens_position"] is None,
          "verified fixed-focus Pi model required")
    w,h=lens["profile"]["size"]
    check(0<args.fps<=60 and 0<args.seconds<=180 and args.gain>0 and
          0<args.exposure_us<1e6/args.fps and args.run_id.strip(),"check capture parameters")
    folder=getattr(args,"raw_folder",None)
    if folder is not None:
        check(args.out.resolve() not in {(folder/name).resolve() for name in
              ("raw.y8","metadata.json")},"reserve raw archive filenames")
        check(not folder.exists(),"raw folder must be new")
        if args.light_roi:
            x,y,sx,sy=args.light_roi
            check(min(x,y)>=0 and min(sx,sy)>0 and x+sx<=w and y+sy<=h,"light ROI")
    from picamera2 import Picamera2
    info=Picamera2.global_camera_info()[args.camera]
    check("imx296" in info["Model"].lower() and info["Id"]==lens["profile"]["id"],
          "calibrate this exact global-shutter sensor first")
    period=round(1e6/args.fps)
    if folder is not None:
        folder.mkdir(parents=True,exist_ok=False)
        # Include one additional in-flight frame and an allowance for metadata.
        check(shutil.disk_usage(folder).free>(math.ceil(args.seconds*args.fps)+1)*w*h+256*2**20,
              "insufficient space for luma frames")
    cam=Picamera2(args.camera)
    cv2.setNumThreads(1)
    det=detector()
    rows=[]
    try:
        cfg=cam.create_video_configuration(main=dict(format="YUV420",size=(w,h)),queue=False,
              controls=dict(FrameDurationLimits=(period,period),AeEnable=False,
                            ExposureTime=args.exposure_us,AnalogueGain=args.gain))
        cam.configure(cfg)
        configured=cam.camera_configuration()["main"]
        check(tuple(configured["size"])==(w,h) and configured["format"]=="YUV420","driver format")
        cam.start()
        time.sleep(2.)
        print("OVERHEAD RECORDING",flush=True)
        with ((folder/"raw.y8").open("xb") if folder is not None else nullcontext()) as raw:
            begin=ns()
            while ns()-begin<args.seconds*1.e9:
                request=cam.wait(cam.capture_request(wait=False),timeout=4.)
                try:
                    received=ns()
                    meta=request.get_metadata()
                    seq=getattr(request.request,"sequence",None)
                    gray=luma_copy(request.make_array("main"),w,h)
                finally:
                    request.release()
                check(profile(lens["camera"],info["Id"],meta,(w,h),lens["profile"]["optics"],None)
                      ==lens["profile"],"camera profile changed")
                row=dict(sensor_ns=int(meta["SensorTimestamp"]),exposure_us=float(meta["ExposureTime"]),
                         received_ns=received,seq=None if seq is None else int(seq))
                if raw is None:
                    row.update(level=brightness(gray,args.light_roi) if args.light_roi else None,
                               corners=corners(gray,det,lens),processed_ns=ns())
                else:
                    check(raw.write(memoryview(gray))==w*h,"short raw frame")
                    row.update(saved_ns=ns())
                rows.append(row)
    finally:
        cam.close()
    result=dict(schema=1,source="pi",clock=CLOCK,boot=boot_id(),run_id=args.run_id,
                camera=lens["camera"],lens=lens_hash(lens),profile=lens["profile"],events=rows)
    if folder is not None:
        from .witness import finalize,decode
        finalize(folder,result,args.light_roi,args.fps)
        result=decode(folder,lens)
        rows=result["events"]
    write(args.out,result)
    print("reference frames",len(rows),"missing anchors or tags",sum(len(r["corners"])<7 for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi",action="store_true",required=True)
    parser.add_argument("--lens",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--fps",type=float,default=60.)
    parser.add_argument("--seconds",type=float,default=20.)
    parser.add_argument("--gain",type=float,required=True)
    parser.add_argument("--exposure-us",type=int,required=True)
    parser.add_argument("--light-roi",type=int,nargs=4,help="raw sensor patch x y w h")
    parser.add_argument("--raw-folder",type=Path,help="new folder for uncompressed Y8 frames and exposure times")
    record(parser.parse_args())
