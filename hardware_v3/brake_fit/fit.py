"""Offline fixed-heading speed step and trailing-edge measurements. Never sends commands."""
from __future__ import annotations
import argparse
import hashlib
import math
from pathlib import Path
import numpy as np
from hardware_v3.stop.log import check,load
from hardware_v3.stop.geometry import rotation,Reference
from hardware_v3.stop.overhead import extract
from hardware_v3.field.session import read,write

HEAD={'F':0.,'L':90.,'B':180.,'R':-90.}
CMD={'F':(1,0),'L':(0,1),'B':(-1,0),'R':(0,-1)}
STATIONS={'upper':380.,'lower':620.}
ROOT=Path(__file__).resolve().parent

def vertices(t,x,e,dt,rest=False):
    """All vertices of the feasible constant-rate position model x=v*t+b, v>=0.

    Per-sample independent absolute time and position bounds. Each observation contributes
    (t-dt)*v+b <= x+e and -(t+dt)*v-b <= -x+e. No extrapolation of a motion envelope.
    """
    if rest:
        lo,hi=max(x)-e,min(x)+e
        return np.array([[0.,lo],[0.,hi]]) if lo<=hi else None
    check(e>0 and dt>=0 and np.ptp(t)>2*dt,"position/time uncertainty exceeds window")
    if len(t)>96:
        # Use a superset of the feasible set, never a narrower interval. The least-squares
        # residual is independently checked at every original observation.
        ix=np.linspace(0,len(t)-1,96,dtype=int)
        t,x=t[ix],x[ix]
    a=np.r_[t-dt,-t-dt,-1.]
    b=np.r_[np.ones(len(t)),-np.ones(len(t)),0.]
    d=np.r_[x+e,-x+e,0.]
    first,second=np.triu_indices(len(a),1)
    det=a[first]*b[second]-a[second]*b[first]
    valid=np.abs(det)>1.e-10
    i,j=first[valid],second[valid]
    q=np.column_stack([(d[i]*b[j]-b[i]*d[j])/det[valid],(a[i]*d[j]-d[i]*a[j])/det[valid]])
    ok=np.ones(len(q),bool)
    for u,v,w in zip(a,b,d):
        ok&=u*q[:,0]+v*q[:,1]<=w+1.e-8
    return q[ok] if ok.any() else None

def plateau(t,x,e,dt,rest=False):
    check(len(t)>=5 and np.ptp(t)>2*dt,"plateau not independently observed")
    if rest: v,b=0.,float(np.median(x))
    else: v,b=np.linalg.lstsq(np.column_stack([t,np.ones_like(t)]),x,rcond=None)[0].tolist()
    q=vertices(t,x,e,dt,rest)
    residual=float(max(abs(x-t*v-b)))
    ok=q is not None and residual<=e+abs(v)*dt+1.e-7 and v>=-1.e-7
    return dict(n=len(t),interval_samples=len(t) if rest else min(len(t),96),
          time_s=[float(min(t)),float(max(t))],slope_mm_s=v,intercept_mm=b,
          residual_mm=residual,linear_fit_within_bounds=bool(ok),
          speed_interval_mm_s=None if q is None else [float(q[:,0].min()),float(q[:,0].max())]),q

def lag(t,x,event,before,after,e,dt,rest=False):
    """Area-equivalent lag from two plateau line intercepts, not MCU or actuation latency."""
    a,p=plateau(t[before]-event,x[before],e,dt)
    b,q=plateau(t[after]-event,x[after],e,dt,rest)
    result=dict(before=a,after=b,equivalent_ms=None,interval_ms=None)
    if not (a['linear_fit_within_bounds'] and b['linear_fit_within_bounds']):
        return dict(result,status='plateau_not_supported')
    if p[:,0].min()<=q[:,0].max()+1.e-7:
        return dict(result,status='speeds_not_separated')
    if not rest and q[:,0].min()<=1.e-7:
        return dict(result,status='low_speed_indistinguishable_from_zero')
    # A linear fractional function with positive denominator reaches extrema at vertices.
    # Loop over one polygon to avoid a large dense array in high-rate captures.
    lo,hi=math.inf,-math.inf
    for v,c in p:
        cross=1000.*(q[:,1]-c)/(v-q[:,0])
        lo=min(lo,float(cross.min()))
        hi=max(hi,float(cross.max()))
    value=1000.*(b['intercept_mm']-a['intercept_mm'])/(a['slope_mm_s']-b['slope_mm_s'])
    check(lo-1.e-4<=value<=hi+1.e-4,'intercept outside interval')
    if value<0 or value>1000.*b['time_s'][0]:
        return dict(result,status='intersection_outside_transition',interval_ms=[lo,hi])
    return dict(result,status='resolved_positive' if lo>0 else 'includes_zero',
                equivalent_ms=float(value),interval_ms=[lo,hi])

def steps(ref,streams,face,pulse=False):
    tx=[v for v in streams['tx'] if ref.start<=v['sent_ns']<=ref.end]
    t=np.array([ref.seconds(v['sent_ns']) for v in tx])
    check(len(tx)>=6 and max(np.diff(np.r_[0.,t,ref.length]))*1.e3<=ref.quality['max_tx_gap_ms']+1.e-6,
          'missing command heartbeat')
    check(all(a['decision_ns']<=b['decision_ns'] for a,b in zip(tx,tx[1:])),'reversed decisions')
    cmd=np.array([v['body_mm_s'] for v in tx],float)
    direct=np.array(CMD[face])
    u=cmd[:,:2]@direct
    check(np.all(u>=0) and np.all(cmd[:,2]==0),'reversal or yaw command')
    k=np.r_[0,np.flatnonzero(np.any(np.diff(cmd,axis=0)!=0,axis=1))+1]
    if not cmd[0].any() and (not pulse or len(k)>=4):k=k[1:]
    if pulse:
        check(len(k)==3 and not cmd[k[-1]].any() and u[k[1]]>0 and
              np.array_equal(cmd[k[1],:2],u[k[1]]*direct) and
              (u[k[0]]==0 or (u[k[0]]>u[k[1]] and np.array_equal(cmd[k[0],:2],u[k[0]]*direct))),
              'pulse requires rest/orthogonal/same-axis higher -> selected face -> full zero')
    else:
        check(np.array_equal(cmd[:,:2],u[:,None]*direct),'one selected face required')
        check(len(k) in (2,3) and np.all(np.diff(u[k])<0) and u[k[-1]]==0,
              'require high > low > 0 or one plateau > 0')
    check([i for i,v in enumerate(tx) if v['brake']]==[k[-1]],'mark first terminal zero once')
    check(all(not v['state'].disabled for v in streams['feedback'] if ref.start<=v['received_ns']<=ref.end),
          'disabled feedback in powered log')
    return tx,t,u,k

def envelope(p,n,w):
    """Directional support of the box and trailing edge along bench +X."""
    d=n*np.abs(np.cos(p[...,2]))+w*np.abs(np.sin(p[...,2]))
    return p[...,0]+d,p[...,0]-d

def measure(ref,streams,face,line_x,half_lane,edge_error,pulse=False):
    check(face in HEAD and 0<line_x<1500 and 0<half_lane<min(line_x,1500-line_x)
          and 0<edge_error<100,'face or line geometry')
    tx,t,u,k=steps(ref,streams,face,pulse)
    cfg=ref.quality
    origin=np.asarray(ref.cfg['world_from_bench_mm_deg'])
    angle=math.radians(origin[2])
    bench_rot=rotation(angle)
    def bench(a):
        p=a.copy()
        p[...,:2]=(a[...,:2]-origin[:2])@bench_rot
        p[...,2]=(a[...,2]-angle-math.radians(HEAD[face])+np.pi)%(2*np.pi)-np.pi
        return p
    # Only actual, usable ID4 frames inside the analysis window go into fits and extrema.
    times,raw=ref.poses['own']
    keep=(times>=0.)&(times<=ref.length)
    times,p=times[keep],bench(raw[keep])
    check(len(times)>10 and np.max(abs(p[:,2]))<math.radians(10.),'align selected face with bench +X')
    px=p[:,0]
    dt=ref.max_error_ms*.001
    n,w=ref.sizes[0]*.5
    if face in 'LR': n,w=w,n
    pre=cfg['pre_duration_s']
    e=cfg['reference_error_mm']
    yaw_e=cfg['reference_yaw_error_deg']
    check(0<yaw_e<10 and pre>4*dt and cfg['rest_duration_s']>4*dt,'measurement precision')
    spatial=e+edge_error+2*math.hypot(n,w)*math.sin(math.radians(yaw_e)/2)
    front,rear=envelope(p,n,w)
    rest=times>=ref.length-cfg['rest_duration_s']
    check(rest.sum()>=5 and min(times[rest])>t[k[-1]]+dt,'rest segment too short')
    final=np.median(p[rest],axis=0)
    check(np.max(np.linalg.norm(p[rest,:2]-final[:2],axis=1))<=cfg['stationary_radius_mm'] and
          np.max(abs(p[rest,2]-final[2]))<=math.radians(cfg['stationary_yaw_deg']) and
          np.ptp(px[rest])<=2*e and np.ptp(p[rest,1])<=2*e,'unsettled end or understated error')
    for r in times[rest]:
        check(np.linalg.norm(ref.velocity(r))<=cfg['rest_speed_mm_s'],'end still moving or noisy')
    clean=[]
    for a,b in zip(k,k[1:]):
        window=(times>=t[b]-pre)&(times<t[b]-dt)&(times>t[a]+dt)
        if not pulse:check(t[b]-t[a]>=pre+dt and window.sum()>=5,'need longer plateau')
        clean.append(window)
    clean.append(rest)
    events={}
    for j,i in enumerate(k[1:]):
        zero=u[i]==0
        name='zero' if zero else ('pulse' if pulse else 'reduce')
        q=t[i]
        # Exact TX and horizon positions are linear interpolants. Report separately from raw samples.
        o=bench(ref.at(q))
        f0,r0=envelope(o,n,w)
        end=t[k[j+2]] if not zero else ref.length
        use=(times>=q)&(times<=end)
        check(use.sum()>=5,'step not observed')
        delay=(dict(status='pulse_no_plateau_fit',equivalent_ms=None,interval_ms=None)
               if pulse else lag(times,px,q,clean[j],clean[j+1],e,dt,zero))
        command=tx[i]
        x_after=px[use]-o[0]
        item=dict(sent_ns=command['sent_ns'],decision_to_tx_ms=(command['sent_ns']-command['decision_ns'])*1.e-6,
            before_cmd_mm_s=int(u[i-1]),after_cmd_mm_s=int(u[i]),duration_to_next_or_end_s=end-q,
            before_body_mm_s=list(tx[i-1]['body_mm_s'][:2]),after_body_mm_s=list(command['body_mm_s'][:2]),fit=delay,
            interpolated_tx_xy_face_deg=[float(o[0]),float(o[1]),math.degrees(o[2])],
            sampled_peak_center_mm=max(0.,float(max(x_after))),
            sampled_peak_front_edge_mm=max(0.,float(max(front[use]-f0))),
            max_cross_drift_mm=float(max(abs(p[use,1]-o[1]))),
            max_face_angle_change_deg=float(np.rad2deg(max(abs(p[use,2]-o[2])))),
            interpolated_horizons={})
        for ms in (150,300,600,1200,2400):
            when=q+.001*ms
            if when>end+1.e-9:
                item['interpolated_horizons'][str(ms)]=None
                continue
            a=bench(ref.at(when))
            f,r=envelope(a,n,w)
            item['interpolated_horizons'][str(ms)]=dict(center_advance_mm=float(a[0]-o[0]),
                  center_minus_new_command_mm=float(a[0]-o[0]-.001*ms*u[i]),
                  cross_mm=float(a[1]-o[1]),front_advance_mm=float(f-f0),rear_advance_mm=float(r-r0),
                  rear_minus_far_line_mm=float(r-line_x-half_lane))
        at_end=bench(ref.at(end))
        f1,r1=envelope(at_end,n,w)
        item['at_next_tx_or_end']=dict(center_mm=float(at_end[0]-o[0]),cross_mm=float(at_end[1]-o[1]),
            front_advance_mm=float(f1-f0),rear_advance_mm=float(r1-r0),rear_minus_far_line_mm=float(r1-line_x-half_lane))
        if zero:
            f,r=envelope(final,n,w)
            item['final_center_mm']=float(final[0]-o[0])
            item['final_front_mm']=float(f-f0)
            item['final_rear_mm']=float(r-r0)
        events[name]=item
    # Sampled line release after the first reduction. Test the trailing corners, never the centre alone.
    t0=t[k[1]]
    clearance=rear-line_x-half_lane
    # A distinct post-change trace includes any following zero. Per-stage horizons above
    # intentionally stop at the next command change.
    through_stop={}
    initial=bench(ref.at(t0))
    f0,r0=envelope(initial,n,w)
    for ms in (150,300,600,1200,2400):
        when=t0+ms*.001
        if when>ref.length+1e-9:
            through_stop[str(ms)]=None
            continue
        a=bench(ref.at(when))
        f,r=envelope(a,n,w)
        through_stop[str(ms)]=dict(center_mm=float(a[0]-initial[0]),cross_mm=float(a[1]-initial[1]),
            front_mm=float(f-f0),rear_mm=float(r-r0),includes_zero=bool(when>t[k[-1]]+1.e-9))
    resolved=np.logical_and.accumulate((clearance>spatial)[::-1])[::-1]
    ids=np.flatnonzero(resolved&(times>=t0)&(times<=times[-1]-cfg['rest_duration_s']+1.e-9))
    known=bool(len(ids))
    clear=dict(line_x_mm=line_x,half_lane_mm=half_lane,sample_edge_error_mm=spatial,
        first_sustained_sample_after_change_ms=float((times[ids[0]]-t0)*1000) if known else None,
        already_clear_on_first_post_change_sample=bool(known and ids[0]==np.searchsorted(times,t0)),
        final_rear_minus_far_line_mm=float(envelope(final,n,w)[1]-line_x-half_lane),
        final_tail_min_margin_after_error_mm=float(np.min(clearance[rest])-spatial),
        samples_only=True,required_remaining_observation_s=cfg['rest_duration_s'])
    return dict(face=face,normal_half_mm=float(n),tangent_half_mm=float(w),plate_error_mm=edge_error,
        measurement_error_mm=e,yaw_error_deg=yaw_e,final_xy_face_deg=[*final[:2].tolist(),math.degrees(final[2])],
        tx_profile='pulse' if pulse else ('one_step' if len(k)==2 else 'two_step'),events=events,line=clear,
        interpolated_from_first_change_through_zero=through_stop)

def analyze(body,log,lens,settings,face,line_x,half_lane,edge_error,pulse=False):
    header,streams=load(body)
    config=read(settings)
    check(config['mode']=='open_brake' and 'stationary' not in header and str(config['setup_id']).strip()
          and isinstance(config['setup_id'],str),'open_brake only with recorded setup')
    frames=read(log)
    check(not any('6' in r['corners'] for r in frames['events']),'no target permitted')
    raw=extract(frames,read(lens),config)
    ref=Reference(header,streams,raw,config)
    return dict(schema=1,motion_authorized=False,source=header['source'],run_id=header['run_id'],
        setup_id=config['setup_id'],reference=ref.report,overhead=raw['summary'],
        sha256={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in
                dict(body=body,log=log,lens=lens,settings=settings).items()},
        **measure(ref,streams,face,line_x,half_lane,edge_error,pulse))

if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    for key in ('body','log','lens','settings','out'):
        q.add_argument('--'+key,type=Path,required=True)
    q.add_argument('--face',choices=HEAD,required=True)
    q.add_argument('--pulse',action='store_true',help='short pulse or orthogonal switch ending at full zero, no lag fit')
    for k in ('line-x','half-lane','edge-error'):
        q.add_argument('--'+k,type=float,required=True)
    params=vars(q.parse_args())
    out=params.pop('out')
    write(out,analyze(**params))
