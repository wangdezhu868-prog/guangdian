"""Explicit Pi-only overhead capture for IDs 0..8. No serial, motor or GPIO access.
The camera path follows hardware_v3.stop.capture. Preserve IDs 7/8, flag ambiguous tags,
and own the Y plane before the camera request is released."""
import argparse, time
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.field.session import read,write
from hardware_v3.field.record import profile
from hardware_v3.field.calibrate import rectify_pixels
from hardware_v3.stop.log import check,ns,boot_id,brightness,CLOCK
from hardware_v3.stop.overhead import detector,lens_hash

def detect(gray,det):
    edges,ids,_=det.detectMarkers(gray)
    result={}
    if ids is not None:
        for k,p in zip(ids.ravel(),edges):
            if k<0 or k>8:continue
            check(str(k) not in result,'duplicate marker')
            result[str(k)]=p.reshape(4,2).astype(float).tolist()
    check('6' not in result,'no dummy target during open trial')
    return result

def record(a):
    check(a.pi and a.isolated_overhead and not a.out.exists(),'explicit Pi and isolated overhead required')
    lens=read(a.lens)
    check(lens['source']=='pi' and not lens['reject'] and lens['profile']['lens_position'] is None,
          'calibrated GS lens required')
    w,h=lens['profile']['size']
    check(0<a.fps<=60 and 0<a.seconds<=180 and a.gain>0 and 0<a.exposure_us<1e6/a.fps
          and a.run_id.strip() and a.camera>=0,'capture parameters')
    from picamera2 import Picamera2
    info=Picamera2.global_camera_info()[a.camera]
    check("imx296" in info['Model'].lower() and info['Id']==lens['profile']['id'],'unverified camera')
    cam=Picamera2(a.camera)
    det=detector()
    cv2.setNumThreads(1)
    period=round(1.e6/a.fps)
    events=[]
    try:
        cam.configure(cam.create_video_configuration(main=dict(format='YUV420',size=(w,h)),queue=False,
            controls=dict(FrameDurationLimits=(period,period),AeEnable=False,
                          ExposureTime=a.exposure_us,AnalogueGain=a.gain)))
        out=cam.camera_configuration()['main']
        check(tuple(out['size'])==(w,h) and out['format']=='YUV420','driver changed stream')
        cam.start()
        time.sleep(2.)
        start=ns()
        print('Overhead acquisition',flush=True)
        while ns()-start<a.seconds*1.e9:
            request=cam.wait(cam.capture_request(wait=False),timeout=4.)
            try:
                received=ns()
                meta=request.get_metadata()
                seq=getattr(request.request,'sequence',None)
                gray=request.make_array('main')[:h,:w].copy()
            finally:request.release()
            check(profile(lens['camera'],info['Id'],meta,(w,h),lens['profile']['optics'],None)==lens['profile'],
                  'profile drift')
            tags=detect(gray,det)
            if tags:
                uv=rectify_pixels(lens,list(tags.values())).reshape(-1,4,2)
                tags={k:v.tolist() for k,v in zip(tags,uv)}
            level=brightness(gray,a.light_roi) if a.light_roi else None
            events.append(dict(sensor_ns=int(meta['SensorTimestamp']),exposure_us=float(meta['ExposureTime']),
                received_ns=received,processed_ns=ns(),seq=None if seq is None else int(seq),corners=tags,level=level))
    finally:cam.close()
    write(a.out,dict(schema=1,source='pi',clock=CLOCK,boot=boot_id(),run_id=a.run_id,
          camera=lens['camera'],lens=lens_hash(lens),profile=lens['profile'],events=events,dual_witness=True))
    print(len(events),sum({'4','7','8'}<=set(x['corners']) for x in events))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('pi','isolated-overhead'):p.add_argument('--'+v,action='store_true',required=True)
    for v,f in [('lens',Path),('out',Path),('run-id',str),('gain',float),('exposure-us',int)]:
        p.add_argument('--'+v,type=f,required=True)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--fps',type=float,default=60.)
    p.add_argument('--seconds',type=float,default=20.)
    p.add_argument('--light-roi',nargs=4,type=int)
    record(p.parse_args())
