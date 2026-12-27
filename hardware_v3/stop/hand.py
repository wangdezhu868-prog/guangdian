"""Stationary, motor-disconnected bench trial with the existing front ONNX model.

This helper has no vehicle I/O. It records the onboard module, against which the
separate global-shutter camera is compared strictly offline.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
import time
import cv2
import numpy as np
from hardware_v3.field.calibrate import lens_spec,mappings
from hardware_v3.field.record import profile
from hardware_v3.field.session import read
from .log import Recorder,brightness,check,ns
from .overhead import lens_hash


class Stationary:
    def __init__(self,lens,plane,centers,pose,model=None):
        from hardware_v3.rival.tracker import RivalTracker
        from rival_vision.infer import DEFAULT,GroundDetector
        check(lens["camera"]=="front" and not lens["reject"] and plane["mount"]=="stock"
              and plane["source"]==lens["source"] and plane["profile"]==lens["profile"]
              and plane["lens_spec"]==lens_spec(lens),"use matched stock front lens and survey")
        self.pose=list(map(float,pose))
        check(len(self.pose)==3 and np.isfinite(self.pose).all() and
              0<=self.pose[0]<=3000 and 0<=self.pose[1]<=2000,"stationary pose")
        self.maps=mappings(lens)
        path=Path(model) if model else DEFAULT
        self.detector=GroundDetector(path,threads=1)
        self.tracker=RivalTracker({"front":plane},centers=centers,
                       min_score=self.detector.threshold,sigma_accel=4500.)
        self.size=tuple(lens["profile"]["size"])
        check(self.size==self.tracker.cameras["front"].size,"camera geometry")
        self.provenance=dict(static_world_pose=self.pose,center_mm=centers["front"],
            lens=lens_hash(lens),plane=lens_hash(plane),threshold=self.detector.threshold,
            onnx=sha256((path/"foot.onnx").read_bytes()).hexdigest())

    def frame(self,log,seq,sensor_ns,received_ns,image,clock=ns):
        check(image.dtype==np.uint8 and image.shape==(self.size[1],self.size[0],3),
              "unexpected RGB888 buffer")
        rectified=cv2.remap(image,*self.maps,cv2.INTER_LINEAR)
        t=sensor_ns*1.e-9
        detections=self.detector.detect(rectified,"front",t)
        fix=self.tracker.update(detections,lambda _:self.pose,clock()*1.e-9)
        ready=clock()
        check(fix is None or abs(fix.time_s-t)<1.e-8,"only current exposure allowed")
        log.camera(seq,sensor_ns,received_ns,ready,None if fix is None else fix.xy,
                   None if fix is None else fix.velocity)
        return fix


def record(a):
    check(a.pi and a.motor_power_isolated and not a.out.exists(),"stationary bench only")
    check(0<a.fps<=60 and 0<a.seconds<120 and 2<a.padding<60 and a.gain>0
          and 0<a.exposure_us<1.e6/a.fps,"capture parameters")
    cv2.setNumThreads(1)
    lens=read(a.lens)
    check(lens["source"]=="pi","real camera calibration required")
    process=Stationary(lens,read(a.plane),read(a.centers),a.pose,a.model)
    p=lens["profile"]
    from picamera2 import Picamera2
    from libcamera import controls
    desc=Picamera2.global_camera_info()[a.camera]
    check(desc["Id"]==p["id"],"different sensor")
    period=round(1.e6/a.fps)
    settings=dict(FrameDurationLimits=(period,period),AeEnable=False,
                  ExposureTime=a.exposure_us,AnalogueGain=a.gain)
    cam=Picamera2(a.camera)
    try:
        if "AfMode" in cam.camera_controls:
            check(p["lens_position"] is not None,"lock focus")
            settings.update(AfMode=controls.AfModeEnum.Manual,LensPosition=p["lens_position"])
        cam.configure(cam.create_video_configuration(main=dict(size=process.size,format="RGB888"),
                                                     controls=settings,queue=False))
        cam.start()
        time.sleep(2.)
        with Recorder(a.out,a.run_id) as log:
            log.meta["stationary"]=dict(**process.provenance,light_roi=a.light_roi,fps=a.fps)
            print("START sync marks, keep vehicle still",flush=True)
            start=ns()+round(a.padding*1e9)
            end=start+round(a.seconds*1e9)
            log.segment(start,end)
            phase=0
            while ns()<end+round(a.padding*1e9):
                if phase==0 and ns()>=start:
                    print("MOVE HAND TARGET ONLY",flush=True)
                    phase=1
                    process.tracker.reset()
                if phase==1 and ns()>=end:
                    print("END sync marks",flush=True)
                    phase=2
                req=cam.wait(cam.capture_request(wait=False),timeout=4.)
                try:
                    received=ns()
                    meta=req.get_metadata()
                    sensor=int(meta["SensorTimestamp"])
                    sequence=int(req.request.sequence)
                    image=req.make_array("main")
                finally: req.release()
                check(p==profile("front",desc["Id"],meta,process.size,p["optics"],p["lens_position"]),
                      "crop or focus changed")
                log.light(sensor,float(meta["ExposureTime"]),brightness(image,a.light_roi))
                if start<=sensor<=end:
                    process.frame(log,sequence,sensor,received,image)
            print("tracker rejections",dict(process.tracker.rejected))
    finally:
        cam.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("--pi","--motor-power-isolated"):
        p.add_argument(flag,required=True,action="store_true")
    for name in ("lens","plane","centers","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--pose",type=float,nargs=3,required=True)
    p.add_argument("--light-roi",type=int,nargs=4,required=True)
    p.add_argument("--fps",type=float,default=20.)
    p.add_argument("--padding",type=float,default=8.)
    p.add_argument("--seconds",type=float,default=8.5)
    p.add_argument("--gain",type=float,required=True)
    p.add_argument("--exposure-us",type=int,required=True)
    record(p.parse_args())
