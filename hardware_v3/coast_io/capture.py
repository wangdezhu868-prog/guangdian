"""Passive IMX296 capture. Stream uncompressed luma first, decode all frames offline."""
from __future__ import annotations
from pathlib import Path
import hashlib
import shutil
import argparse
import math
import time
import cv2
import numpy as np
from hardware_v3.field.session import read,write
from hardware_v3.field.record import profile
from hardware_v3.field.calibrate import rectify_pixels
from hardware_v3.stop.overhead import detector,lens_hash
from hardware_v3.stop.log import CLOCK,boot_id,ns,check


def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda:fp.read(2**20),b""):h.update(chunk)
    return h.hexdigest()


def tags(gray,lens,det):
    # Extend stop.overhead.detect to ID 7. ID 5 remains an independent ground check.
    corners,ids,_=det.detectMarkers(gray)
    if ids is None:return {}
    result={}
    for key,q in zip(ids.ravel(),corners):
        if 0<=key<=7:
            if str(key) in result:return {}
            result[str(key)]=rectify_pixels(lens,q).reshape(4,2).tolist()
    return result


def take(a):
    lens=read(a.lens)
    p=lens["profile"]
    check(a.pi and a.isolated and a.run_id.strip() and 1<=a.seconds<=30 and
          20<=a.fps<=60 and 0<a.exposure_us<1e6/a.fps and math.isfinite(a.gain) and a.gain>0,
          "motor-isolated bench and camera parameters")
    check(a.camera>=0 and lens["source"]=="pi" and not lens["reject"] and
          p["lens_position"] is None,"fixed, calibrated global-shutter lens")
    from picamera2 import Picamera2
    info=Picamera2.global_camera_info()[a.camera]
    check("imx296" in info["Model"].lower() and p["id"]==info["Id"],"wrong camera ID or shutter")
    w,h=p["size"]
    count=math.ceil(a.seconds*a.fps)
    a.folder.mkdir(parents=True,exist_ok=False)
    check(shutil.disk_usage(a.folder).free>count*w*h+256*2**20,"insufficient space")
    period=round(1e6/a.fps)
    rows=[]
    path=a.folder/"raw.y8"
    cam=Picamera2(a.camera)
    try:
        cam.configure(cam.create_video_configuration(main=dict(format="YUV420",size=(w,h)),queue=False,
             controls=dict(FrameDurationLimits=(period,period),AeEnable=False,ExposureTime=a.exposure_us,
                           AnalogueGain=a.gain)))
        cfg=cam.camera_configuration()["main"]
        check(cfg["format"]=="YUV420" and tuple(cfg["size"])==(w,h),"driver format")
        cam.start()
        time.sleep(2.)
        with path.open("xb") as out:
            print("BEGIN, hand only. Keep still before and after the slide.",flush=True)
            for _ in range(count):
                req=cam.wait(cam.capture_request(wait=False),timeout=4.)
                try:
                    received=ns()
                    meta=req.get_metadata()
                    seq=int(req.request.sequence)
                    # Detach before releasing any libcamera buffer, even without row padding.
                    image=req.make_array("main")[:h,:w].copy(order="C")
                finally:req.release()
                check(image.dtype==np.uint8 and image.shape==(h,w) and
                      profile(lens["camera"],info["Id"],meta,(w,h),p["optics"],None)==p,"crop or format")
                check(out.write(memoryview(image))==w*h,"short raw frame")
                rows.append(dict(sensor_ns=int(meta["SensorTimestamp"]),seq=seq,
                     exposure_us=float(meta["ExposureTime"]),received_ns=received,saved_ns=ns()))
            print("END",flush=True)
    finally:cam.close()
    info=dict(schema=1,source="pi",clock=CLOCK,boot=boot_id(),run_id=a.run_id,profile=p,
              camera=lens["camera"],lens=lens_hash(lens),events=rows,requested_fps=a.fps,
              raw_sha256=file_digest(path),complete=True)
    write(a.folder/"metadata.json",info)


def decode(folder,lens):
    m=read(folder/"metadata.json")
    check(m["schema"]==1 and m["complete"] is True and m["profile"]==lens["profile"] and
          m["source"]==lens["source"] and not lens["reject"] and m["lens"]==lens_hash(lens),
          "incomplete run or different optics")
    path=folder/"raw.y8"
    w,h=m["profile"]["size"]
    check(path.stat().st_size==len(m["events"])*w*h and m["raw_sha256"]==file_digest(path),
          "raw stream truncated or changed")
    cv2.setNumThreads(1)
    det=detector()
    with path.open("rb") as f:
        for row in m["events"]:
            gray=np.frombuffer(f.read(w*h),np.uint8).reshape(h,w)
            row["corners"]=tags(gray,lens,det)
    m["offline_only"]=True
    return m


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    take_parser=sub.add_parser("take")
    for key in ("pi","isolated"):take_parser.add_argument("--"+key,action="store_true",required=True)
    take_parser.add_argument("--fps",type=int,default=60)
    take_parser.add_argument("--camera",type=int,default=0)
    take_parser.add_argument("--seconds",type=float,default=6.)
    take_parser.add_argument("--gain",type=float,required=True)
    take_parser.add_argument("--exposure-us",type=int,required=True)
    take_parser.add_argument("--run-id",required=True)
    decode_parser=sub.add_parser("decode")
    decode_parser.add_argument("--out",required=True,type=Path)
    for parser in (take_parser,decode_parser):
        parser.add_argument("folder",type=Path)
        parser.add_argument("--lens",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="take":take(a)
    else:write(a.out,decode(a.folder,read(a.lens)))
