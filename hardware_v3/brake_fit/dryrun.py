"""Synthetic wire events + projected ArUco corners. No hardware or model authorization."""
import argparse
import math
import struct
import tempfile
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.stop import dryrun as gen
from hardware_v3.stop.geometry import rotation
from hardware_v3.stop.overhead import lens_hash
from hardware_v3.stop.log import Recorder,CLOCK
from .fit import HEAD,CMD,ROOT,STATIONS,write,analyze
from .bench import evaluate

def hinge(t,start,ramp):
    u=max(0,t-start)
    return .5*u*u/ramp if u<ramp else u-.5*ramp

def path(t,one=False,angle=0.,low=60.):
    # Smoothly ramp down after deliberately injected dead time. Values are software tests.
    high=low if one else 180.
    x=300+high*t+(low-high)*hinge(t,1.09,.30)-low*hinge(t,2.58,.24)
    a=np.clip((t-2.5)/.3,0.,1.)
    return x,500+4*a,float(angle*a)

def trial(dst,face='L',one=False,angle=0.,low=60,err=.1,dual=False,missing=False,
          dummy=False,skip=False,rotate=False,pulse=None):
    name='SYN-'+Path(dst).name
    c=gen.configuration('open_brake',name,'optical' if dual else 'shared_host')
    c['analysis'].update(reference_error_mm=err,reference_yaw_error_deg=.02,relative_edge_speed_bound_mm_s=None)
    if rotate:c['world_from_bench_mm_deg']=[240.,90.,53.]
    lens=dict(source='synthetic',reject=[],camera='front',profile=dict(id='SIM',size=[1456,1088],
              crop=None,lens_position=None,optics='SIM'),K=gen.K,rectified_K=gen.K,D=[0.]*5,model='pinhole')
    p=dict(body=dst/'body.jsonl',log=dst/'top.json',settings=dst/'settings.json',lens=dst/'lens.json')
    write(p['settings'],c)
    write(p['lens'],lens)
    def ns(t):return gen.T0+round(t*1.e9)
    def brightness(t):return [30.,230.][sum(t>=z for z in [-2.40,-1.96,-1.11,5.27,6.36,6.92])%2]
    frames=[]
    span=range(-150,380) if dual else range(-5,230)
    for i in span:
        t=i*.02
        x,y,yaw=path(t,one,angle,low)
        if pulse:
            # Profiles are synthetic orthogonal step, same-axis cap, or step from rest.
            # A finite pulse is followed by coasting and a sustained zero.
            prior=450 if pulse=='cap' else 0
            low=325 if pulse=='cap' else 380
            begin=0.9 if pulse=='cap' else 2.2
            finish=1.5 if pulse=='cap' else 2.5
            x=245+prior*t+(low-prior)*hinge(t,begin+.04,.18)-low*hinge(t,finish+.05,.16)
            y=500.
            if pulse=='turn':
                sign=1 if face=='L' else -1
                y+=sign*80*(t-hinge(t,begin+.04,.15)-(begin+.115))
        corners={str(k):gen.project(k,u) for k,u in gen.GROUND.items()}
        center=np.asarray([x,y])
        ids=gen.PLATE@rotation(math.radians(HEAD[face]+yaw)).T+center
        if not missing or i not in range(123,131):
            corners['4']=([728,544]+1700.*(ids-[750,500])/(2400-260)).tolist()
        if dummy:corners['6']=gen.project(6,[1200.,500.])
        stamp=gen.O0+round(t*1.e9/1.000050) if dual else ns(t)
        frames.append(dict(sensor_ns=stamp-500_000,received_ns=stamp+4_000_000,processed_ns=stamp+7_000_000,
                         exposure_us=1000.,level=brightness(t) if dual else None,corners=corners,seq=i+170))
    write(p['log'],dict(schema=1,source='synthetic',clock=CLOCK,run_id=name,events=frames,
        boot='SYNTHETIC-TOP' if dual else 'SYNTHETIC-BODY',lens=lens_hash(lens),camera='front',profile=lens['profile']))
    with Recorder(p['body'],name,source='synthetic') as log:
        log.segment(ns(0),ns(4.5))
        if dual:
            for i in span:log.light(ns(.02*i)-500_000,1000.,brightness(i*.02))
        for i in range(91):
            if skip and i==18:continue
            t=i/20
            u,v=CMD[face]
            cmd=(180 if not one and i<20 else low) if i<50 else 0
            if pulse:
                cmd=low if begin<=t<finish else (450 if pulse=='cap' and t<begin else 0)
                if pulse=='turn' and t<begin:
                    u,v,cmd=1,0,80
            packet=gen.wire(struct.pack('>BBBhhh',0x7b,0,0,u*cmd,v*cmd,0))
            log.tx(ns(t),packet,ns(t-.005),brake=(t==finish if pulse else i==50))
    return dict(**p,face=face,line_x=426.,half_lane=33.5,edge_error=.15,pulse=bool(pulse))

def manual(report):
    rows=[]
    x,y,deg=report['final_xy_face_deg']
    a=math.radians(deg)
    for name,sy in STATIONS.items():
        expected=x+147/math.cos(a)-(sy-y)*math.tan(a)
        rows.append(dict(source='synthetic',run_id=report['run_id'],setup_id=report['setup_id'],
            face=report['face'],track=name,probe_y_mm=sy,known_x_mm=750.,cal_pointer_mm=750.8,
            cal_gap_mm=.5,final_pointer_mm=expected+.8,final_gap_mm=.5,total_manual_error_mm=.4,
            usable_half_mm=146.8,isolated='yes',tip_on_flat='yes',no_shift='yes'))
    return rows

def run(folder):
    cv2.setNumThreads(1)
    out={}
    cases={f:dict(face=f,rotate=True) for f in HEAD}
    cases.update(imprecise=dict(err=4.),turn=dict(angle=2.),single=dict(face='R',one=True),
                 too_slow=dict(err=4.,one=True,low=12),independent_clocks=dict(dual=True),
                 lateral_300=dict(pulse='turn'),cap_600=dict(pulse='cap',face='F'),rest_300=dict(pulse='rest'))
    for name,opts in cases.items():
        report=analyze(**trial(folder/name,**opts))
        report['static']=evaluate(manual(report),report)
        out[name]=report
        print(name,[(k,v['fit']['status'],v['fit']['equivalent_ms']) for k,v in report['events'].items()],
              report['line']['final_tail_min_margin_after_error_mm'])
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--keep',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.keep:summary=run(args.keep)
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as t:summary=run(Path(t))
    write(args.out,summary)
