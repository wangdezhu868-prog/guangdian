"""Read-only synchronized reversal reconstruction. Cannot send motor commands."""
from pathlib import Path
import argparse,csv,hashlib,math
import numpy as np
from hardware_v3.stop.log import check,load,stamp
from hardware_v3.stop.overhead import extract,marks,Bench,GROUND
from hardware_v3.stop.geometry import Reference,rotation
from hardware_v3.brake_fit.reversal import measure,FIELDS
from hardware_v3.field.session import read,write

AXES={'+x':(1.,0.),'-x':(-1.,0.),'+y':(0.,1.),'-y':(0.,-1.)}
CORNERS=('front_left','front_right','rear_left','rear_right')
ROOT=Path(__file__).resolve().parent

def positive(v):
    check(type(v) in (int,float) and math.isfinite(v) and v>0,'require measured positive value')
    return v

def candidates(streams):
    window=streams['segment'][0]
    last=None
    choices=[]
    for v in streams['tx']:
        now=v['sent_ns']
        u,l,r=v['body_mm_s']
        if window['start_ns']<=now<=window['end_ns'] and u==0 and l!=0 and r==0 and last!=(u,l,r):
            choices.append(dict(sent_ns=now,from_body_mm_s=last,to_left_mm_s=l,
                full_time_coverage=window['start_ns']<=now-150000000 and now+600000000<=window['end_ns']))
        last=(u,l,r)
    return choices

def sides(p,size):
    # Head-forward, right-positive coordinates mapped to world X-right, Y-down.
    d=np.array([[1,-1],[1,1],[-1,-1],[-1,1]])*(np.asarray(size)/2)
    return np.stack([row[:2]+d@rotation(row[2]).T for row in p])

def bracket(t,lo,hi):
    i=int(np.searchsorted(t,lo,side='right'))-1
    j=int(np.searchsorted(t,hi,side='left'))
    check(0<=i<j<len(t),'unbracketed time window')
    return slice(i,j+1)

def angle(a):
    return math.atan2(a[1],a[0])

def witness(log,lens,cfg,header,streams,raw,spec,lo,hi):
    # Two independent lower tags form a rigid baseline. The centre of ID4 is never used
    # to infer the lower pair pose. Compare only same-exposure measurements.
    for key in ('side_error_mm','baseline_error_mm','center_agreement_mm','yaw_agreement_deg'):
        positive(spec[key])
    offsets=np.array([spec[i]['offset_forward_right_mm'] for i in ('7','8')],float)
    check(offsets.shape==(2,2) and np.isfinite(offsets).all() and
          (offsets[0]>0).all() and (offsets[1]<0).all(),'7 front-right and 8 rear-left')
    base=offsets[0]-offsets[1]
    for k in ('7','8'):
        for key in ('height_mm','black_mm'):positive(spec[k][key])
    w,h=log['profile']['size']
    valid=[marks(r,w,h,cfg['optics']['minimum_side_px']) for r in log['events']]
    bench=Bench([q for q in valid if set(GROUND)<=set(q)],lens['rectified_K'])
    both=[];res=[]
    for event,q in zip(raw['events'],valid):
        data=None
        if event['own'] is not None and 7 in q and 8 in q:
            tags=[bench.body(q[k],dict(spec[str(k)],offset_forward_right_mm=[0,0],yaw_offset_deg=0),
                             spec['side_error_mm']) for k in (7,8)]
            if all(u is not None for u in tags):
                pts=np.array(tags)[:,:2]
                v=pts[0]-pts[1]
                a=angle(v)-angle(base)
                point=pts.mean(0)-rotation(a)@offsets.mean(0)
                x,y,deg=event['own']
                orientation=max(abs(math.remainder(math.degrees(a)-u[2],360.)) for u in tags)
                res.append([event['sensor_ns'],np.linalg.norm(point-[x,y]),
                            abs(math.remainder(math.degrees(a)-deg,360.)),
                            abs(np.linalg.norm(v)-np.linalg.norm(base)),orientation])
                data=[*point,math.degrees(a)]
        both.append(dict(event,own=data))
    common=Reference(header,streams,dict(raw,events=both),cfg)
    # Keep synchronization exactly as in stop.Reference, even with dual camera clocks.
    ts,poses=common.poses['own']
    ref=Reference(header,streams,raw,cfg)
    cut=bracket(ts,lo,hi)
    diff=poses[cut]-ref.at(ts[cut])
    center=float(np.linalg.norm(diff[:,:2],axis=1).max())
    degrees=float(np.max(abs((np.rad2deg(diff[:,2])+180)%360-180)))
    baseline=float(max(a[3] for a in res))
    orientation=float(max(a[4] for a in res))
    check(baseline<=spec['baseline_error_mm'],'witness separation inconsistent')
    check(orientation<45.,'check arrows and marker IDs')
    check(center<=spec['center_agreement_mm'] and degrees<=spec['yaw_agreement_deg'],
          'ID4 disagrees with independent diagonal markers')
    return dict(common_frames=common.report['own'],max_center_error_mm=center,max_heading_error_deg=degrees,
                baseline_mm=float(np.linalg.norm(base)),max_baseline_error_mm=baseline,
                max_tag_direction_disagreement_deg=orientation)

def commands(ref,streams,event,vec):
    tx=[r for r in streams['tx'] if ref.start<=r['sent_ns']<=ref.end]
    t=np.array([(r['sent_ns']-event)*1.e-9 for r in tx])
    check(event in {q['sent_ns'] for q in candidates(streams)},'select first pure lateral TX, not a heartbeat')
    k=next(i for i,q in enumerate(tx) if q['sent_ns']==event)
    check(k>0 and t[0]<=-.15 and t[-1]>=.60,'incomplete command window')
    span=bracket(t,-.15,.60)
    check(np.diff(t[span]).max()*1000<=ref.quality['max_tx_gap_ms']+1.e-6,'heartbeat gap')
    check(all(a['decision_ns']<=b['decision_ns'] for a,b in zip(tx,tx[1:])),'decision order')
    # Do not reject mixed or negative incoming motion. No demand that a zero or stop follows.
    rates=[]
    for r in tx:
        u,v,_=r['body_mm_s']
        yaw=ref.at(ref.seconds(r['sent_ns']))[2]
        rates.append(float((rotation(yaw)@np.array([u,-v]))@vec))
    check(rates[k]>.98*abs(tx[k]['body_mm_s'][1]),'wrong world axis or excessive heading error')
    def integrate(start,end):
        dt=np.maximum(0.,np.minimum(t[1:],end)-np.maximum(t[:-1],start))
        return float(dt@np.asarray(rates[:-1]))
    def segment(ms):
        return integrate(0.,ms*.001)
    change=next((i for i in range(k+1,len(tx)) if tx[i]['body_mm_s']!=tx[k]['body_mm_s']),None)
    return dict(prior_body=tx[k-1]['body_mm_s'],selected_body=tx[k]['body_mm_s'],
        decision_to_tx_ms=(event-tx[k]['decision_ns'])*1.e-6,
        previous_tx_projected_mm_s=rates[k-1],prior_150_projected_mean_mm_s=integrate(-.15,0.)/.15,
        next_change_ms=None if change is None else t[change]*1000.,
        integrated_mm={str(ms):segment(ms) for ms in (150,300,600)})

def timing(t,values,error):
    # Values come only from genuine post-write exposures, relative to an interpolated origin.
    j=int(np.argmin(values))
    positive=np.flatnonzero((np.arange(len(t))>j)&(values>values[j]+2*error))
    return dict(min_sample_mm=float(values[j]),min_sample_ms=float(t[j]),
        reversed_excursion_mm=max(0.,-float(values[j])),
        first_recovery_from_min_sample_ms=float(t[positive[0]]) if len(positive) else None)

def reconstruct(ref,streams,trial):
    event=stamp(trial['event_sent_ns'])
    axis=trial['axis']
    check(axis in AXES,'specify signed WORLD axis')
    vec=np.array(AXES[axis])
    t0=ref.seconds(event)
    check(event-150000000>=ref.start and event+600000000<=ref.end,'record -150 through +600 ms')
    check(all(not r['state'].disabled for r in streams['feedback']
              if event-150000000<=r['received_ns']<=event+600000000),'disabled feedback')
    control=commands(ref,streams,event,vec)
    bounds=np.asarray(trial['bounds_world_mm'],float)
    check(bounds.shape==(4,) and np.isfinite(bounds).all() and np.all(bounds[2:]>bounds[:2]),'world bounds')
    edge=positive(trial['edge_fit_error_mm'])
    size=ref.sizes[0]
    e=ref.quality['reference_error_mm']
    theta=ref.quality['reference_yaw_error_deg']
    check(theta<90,'yaw error invalid')
    spatial=e+edge+np.linalg.norm(size)*math.sin(math.radians(theta)/2)
    times,positions=ref.poses['own']
    ids=bracket(times,t0-.15,t0+.60)
    # Round back to integer nanoseconds before changing units, exactly as in stop.ClockMap.
    t=np.rint((times[ids]-t0)*1.e9)*1.e-6
    p=positions[ids]
    rows=np.column_stack([t,p[:,:2],np.ones(len(t))])
    budget=ref.quality['max_frame_gap_ms']
    check(0<budget<=150,'invalid observation budget')
    old=measure(rows,axis,min(150.,budget+1.e-7))
    o=ref.at(t0)
    corners=sides(p,size)
    anchors=np.array([[np.interp(0.,t,corners[:,i,j]) for j in range(2)] for i in range(4)])
    signed=(p[:,:2]-o[:2])@vec
    track=(corners-anchors)@vec
    along=corners@vec
    front=along.max(1)-max(anchors@vec)
    rear=along.min(1)-min(anchors@vec)
    use=(t>=0)&(t<=600.)
    check(use.sum()>=5,'insufficient reference samples')
    obs=t[use]
    gap=max(np.diff(t))
    bound=trial['independent_max_edge_speed_mm_s']
    center_allowance=edge_allowance=None
    if bound is not None:
        positive(bound)
        limit=bound*.001*(np.diff(t)+2*ref.max_error_ms)
        step=np.linalg.norm(np.diff(corners,axis=0),axis=2)
        check(np.all(step<=limit[:,None]+2*spatial) and
              np.all(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)<=limit+2*e),
              'observations contradict speed bound')
        time_allowance=bound*.001*(ref.max_error_ms+.5*gap)
        center_allowance=2*(e+time_allowance)
        # Linear attitude interpolation may rotate a corner on an arc. Interpolate
        # each observed corner position separately for bounded endpoint differences.
        edge_allowance=2*(spatial+time_allowance)
    def status(amount,allowance):
        if allowance is None:return 'no_independent_speed_bound'
        return 'behind' if amount<-allowance else 'ahead' if amount>allowance else 'uncertain'
    summaries={}
    for at in (150,300,600):
        x=float(np.interp(at,t,signed))
        c=[float(np.interp(at,t,track[:,j])) for j in range(4)]
        dh=np.array(c)+np.array(anchors@vec)
        summaries[str(at)]=dict(center_mm=x,center_direction=status(x,center_allowance),
            corner_mm=dict(zip(CORNERS,c)),front_edge_mm=float(dh.max()-max(anchors@vec)),
            rear_edge_mm=float(dh.min()-min(anchors@vec)),corner_direction={k:status(y,edge_allowance) for k,y in zip(CORNERS,c)},
            minus_projected_command_mm=x-control['integrated_mm'][str(at)])
    assert abs(summaries['300']['center_mm']-old['signed_mm_300'])<1.e-5
    # Evaluate all four signed boundary margins for each physical corner.
    xmin,ymin,xmax,ymax=bounds
    m=np.stack((corners[...,0]-xmin,corners[...,1]-ymin,xmax-corners[...,0],ymax-corners[...,1]),axis=2)
    which=np.unravel_index(np.argmin(m[use]),m[use].shape)
    q=float(m[use][which])
    support_window=bracket(t,0.,600.)
    supported=None if bound is None else float(m[support_window].min()-edge_allowance/2)
    movement=timing(obs,signed[use],e)
    if center_allowance is not None:
        confirmed=np.flatnonzero(signed[use]<-center_allowance)
        back=np.flatnonzero((np.arange(len(obs))>(confirmed[0] if len(confirmed) else len(obs)))&
                            (signed[use]>center_allowance))
        movement['sample_confirmed_return_after_negative_ms']=float(obs[back[0]]) if len(back) else None
    return dict(axis=axis,event_sent_ns=event,command=control,legacy_reversal=old,
        actual_observations=len(t),horizons=summaries,center_response=movement,
        front_response=timing(obs,front[use],spatial),rear_response=timing(obs,rear[use],spatial),
        worst_cross_track_abs_mm=float(np.abs((p[use,:2]-o[:2])@np.abs(vec[::-1])).max()),
        uncertainty=dict(clock_ms=ref.max_error_ms,center_mm=e,corner_mm=spatial,
            signed_center_change_mm=center_allowance,signed_corner_change_mm=edge_allowance),
        boundary=dict(world_xyxy_mm=bounds.tolist(),min_post_change_sample_mm=q,at_ms=float(obs[which[0]]),
            corner=CORNERS[which[1]],side=['xmin','ymin','xmax','ymax'][which[2]],
            sampled='outside' if q<-spatial else 'uncertain' if q<=spatial else 'inside',
            conditional_continuous_margin_mm=supported)),rows

def replay(body,log,lens,settings,trial):
    head,s=load(body)
    cfg=read(settings);frames=read(log);camera=read(lens);run=read(trial)
    check(cfg['mode']=='open_brake' and 'stationary' not in head and run['source']==head['source']
          and head['run_id']==run['run_id'] and run['setup_id']==cfg['setup_id'] and run['setup_id'].strip(),
          'empty-course open_brake only, same setup, run and origin')
    check(run['fixed_plates_confirmed'] is True and run['empty_course_confirmed'] is True,'conditions not confirmed')
    check(not any('6' in f['corners'] for f in frames['events']),'remove dummy')
    raw=extract(frames,camera,cfg)
    ref=Reference(head,s,raw,cfg)
    audit=None
    if run['witness'] is not None:
        t0=ref.seconds(run['event_sent_ns'])
        audit=witness(frames,camera,cfg,head,s,raw,run['witness'],t0-.15,t0+.60)
    else:
        check(not frames.get('dual_witness') and not any({'7','8'}&set(f['corners']) for f in frames['events']),
              'do not silently discard recorded witnesses')
    r,rows=reconstruct(ref,s,run)
    sources=dict(body=body,log=log,lens=lens,settings=settings,trial=trial)
    r.update(mode='offline_only',schema=1,source=head['source'],motion_authorized=False,run_id=head['run_id'],
        setup_id=run['setup_id'],witness=audit,reference=ref.report,
        sha256={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in sources.items()})
    return r,rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('body',type=Path)
    for k in ('log','lens','settings','trial','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if all(v is None for k,v in vars(a).items() if k!='body'):
        print(candidates(load(a.body)[1]))
    elif any(v is None for v in vars(a).values()):p.error('provide all inputs')
    else:
        r,v=replay(a.body,a.log,a.lens,a.settings,a.trial)
        a.out.mkdir(parents=True,exist_ok=False)
        with (a.out/'reversal.csv').open('x',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(FIELDS)
            for t,x,y,_ in v:w.writerow((t,x,y,1))
        write(a.out/'report.json',r)
        print(r['source'],r['legacy_reversal'],r['boundary'])
