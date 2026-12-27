"""Analytic motion -> synthetic projected tag corners and wire logs -> standard replay."""
import argparse,math,struct,tempfile
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.stop import dryrun as g
from hardware_v3.stop.log import Recorder,CLOCK
from hardware_v3.stop.geometry import rotation
from hardware_v3.stop.overhead import lens_hash
from .replay import ROOT,AXES,write,replay

def integral(t,start,width):
    u=max(t-start,0)
    return .5*u*u/width if u<width else u-width/2

def trajectory(t,axis='+y',prior=-350.,turn=2.):
    # All velocities, dimensions and delays here are synthetic. No physical targets.
    displacement=prior*t+(380-prior)*integral(t,.09,.30)-220*integral(t,.39,.18)
    n=np.array(AXES[axis])
    center=np.array([750.,500.])+n*displacement+np.abs(n[::-1])*20*integral(t,0.,.2)
    yaw={'+x':90.,'-x':-90.,'+y':0.,'-y':0.}[axis]+turn*np.clip(t/.3,0.,1.)
    return center,rotation(math.radians(yaw))

def trial(folder,axis='+y',prior=-350.,turn=2.,legacy=False,flex=False,dual=False,drop=False,
          hole=False,dummy=False,opposite_only=False,nobound=False,missing_pair=False):
    name='SYN-'+folder.name
    cfg=g.configuration('open_brake',name,'optical' if dual else 'shared_host')
    cfg['analysis'].update(reference_error_mm=.3,reference_yaw_error_deg=.1,relative_edge_speed_bound_mm_s=None)
    lens=dict(source='synthetic',reject=[],camera='front',profile=dict(id='SIM',size=[1456,1088],
              crop=None,lens_position=None,optics='SIM'),K=g.K,rectified_K=g.K,D=[0.]*5,model='pinhole')
    dst=dict(body=folder/'body.jsonl',log=folder/'top.json',lens=folder/'lens.json',
             settings=folder/'settings.json',trial=folder/'trial.json')
    spec={'7':dict(height_mm=142.6,black_mm=30.,offset_forward_right_mm=[126.5,103.]),
          '8':dict(height_mm=142.6,black_mm=30.,offset_forward_right_mm=[-126.5,-103.]),
          'side_error_mm':.3,'baseline_error_mm':.3,'center_agreement_mm':.5,'yaw_agreement_deg':.2}
    instructions=dict(run_id=name,setup_id=cfg['setup_id'],source='synthetic',axis=axis,event_sent_ns=g.T0,
        bounds_world_mm=[0,300,1500,1000],edge_fit_error_mm=.15,
        independent_max_edge_speed_mm_s=None if nobound else 500.,empty_course_confirmed=True,
        fixed_plates_confirmed=True,witness=None if legacy else spec)
    write(dst['lens'],lens);write(dst['settings'],cfg);write(dst['trial'],instructions)
    frames=[]
    def ns(t):return g.T0+round(t*1.e9)
    def brightness(t):return [30.,230.][sum(t>=z for z in [-2.52,-2.03,-1.12,1.56,2.28,3.34])%2]
    span=range(-150,195) if dual else range(-25,51)
    for i in span:
        t=i/50
        center,a=trajectory(t,axis,prior,turn)
        tags={str(k):g.project(k,v) for k,v in g.GROUND.items()}
        for marker in ('4','7','8'):
            if (legacy and marker!='4') or (marker=='7' and missing_pair and i in range(8,18)):continue
            if marker=='4' and hole and i in range(6,13):continue
            z=cfg['own'] if marker=='4' else spec[marker]
            pts=center+(g.PLATE*(z['black_mm']/50.)+z['offset_forward_right_mm'])@a.T
            if marker=='4' and flex and i in range(5,12):pts[:,1]+=2.5
            tags[marker]=([728,544]+1700.*(pts-[750,500])/(2400-z['height_mm'])).tolist()
        if dummy:tags['6']=g.project(6,[1200.,500.])
        now=(g.O0+round(t*1.e9/1.000050)) if dual else ns(t)
        frames.append(dict(sensor_ns=now-500000,received_ns=now+4000000,processed_ns=now+7000000,
             exposure_us=1000.,level=brightness(t) if dual else None,corners=tags,seq=i+170))
    write(dst['log'],dict(schema=1,source='synthetic',clock=CLOCK,run_id=name,events=frames,
        boot='SYNTHETIC-TOP' if dual else 'SYNTHETIC-BODY',lens=lens_hash(lens),camera='front',
        profile=lens['profile'],dual_witness=not legacy))
    with Recorder(dst['body'],name,source='synthetic') as log:
        log.segment(ns(-.30),ns(.90))
        if dual:
            for i in span: log.light(ns(.02*i)-500000,1000.,brightness(i*.02))
        for i in range(-6,19):
            if drop and i==2:continue
            t=i/20
            sign=-1 if axis=='+y' else 1
            # A mixed command is intentionally accepted before the first requested sidestep.
            f=40 if i<0 and not opposite_only else 0
            l=sign*(round(prior) if i<0 else 380 if i<6 else 160)
            packet=g.wire(struct.pack('>BBBhhh',0x7b,0,0,f,l,0))
            log.tx(ns(t),packet,ns(t-.005))
    return dst

def dry(folder):
    cv2.setNumThreads(1)
    options=dict(reverse={},mirrored=dict(axis='-y'),mixed=dict(axis='+x'),negative_x=dict(axis='-x'),
        optical=dict(dual=True),weak=dict(prior=-120),legacy=dict(legacy=True,opposite_only=True),
        unresolved=dict(nobound=True),flex=dict(flex=True),missing_id4=dict(hole=True),
        missing_id7=dict(missing_pair=True),tx_loss=dict(drop=True),dummy=dict(dummy=True))
    out={}
    for k,opts in options.items():
        try:result,_=replay(**trial(folder/k,**opts))
        except ValueError as ex:result=dict(rejected=str(ex))
        print(k,result.get('rejected',result.get('legacy_reversal')))
        assert ('rejected' in result)==(k in ('flex','missing_id4','missing_id7','tx_loss','dummy'))
        out[k]=result
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--keep',type=Path)
    args=p.parse_args()
    if args.keep:result=dry(args.keep)
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as t:result=dry(Path(t))
    write(args.out,result)
