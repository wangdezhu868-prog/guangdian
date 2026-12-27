"""Read the existing coast_io corner logs with two fixed rigid markers and a free puck."""
import math,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from hardware_v3.stop.overhead import Bench,marks,GROUND,lens_hash
from hardware_v3.stop.log import CLOCK,stamp,check
from .geometry import ROOT,TAGS,STROKE,TIP,CENTRE,GAP,R,CASES,SLOPES


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))

def write(path,v):
    payload=json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)
    with Path(path).open("x",encoding="utf-8") as f:f.write(payload+"\n")

def setup(c):
    check(c["source"] in ("pi","synthetic") and c["schema"]==1,"setup")
    for name in ("surface","piece","batch","front_face"):
        check(isinstance(c[name],str) and c[name].strip() and c[name]!="TBD","missing "+name)
    check(c["front_face"] in "FLBR" and len(c["front_face"])==1,"face")
    for key,a,b in [("plate_n_mm",146,148),("tip_mm",146,147.5),("radius_mm",32,35),
            ("mass_g",2,120),("floor_mu",.02,.9),("floor_error",.001,.2),("puck_bound_mm",.01,5),
            ("tag_bound_mm",.01,2),("assembly_bound_mm",.01,2),("max_anchor_mm",.1,5),("max_exposure_us",10,3500)]:
        x=c[key];check(type(x) in (float,int) and a<=x<=b,key)
    check(.01<c["floor_mu"]-c["floor_error"]<c["floor_mu"]+c["floor_error"]<1,"ground uncertainty")
    check(.01<=c["plate_n_mm"]-c["tip_mm"]<=.75,"measured miter")
    for i in (4,6,7):
        tag=c[str(i)]
        h=17 if i==4 else 6
        with_ring=32 if i==4 else 50
        check(abs(tag["height_mm"]-h)<=2 and abs(tag["black_mm"]-with_ring)<=1 and abs(tag["yaw_offset_deg"])<4,"label")
        check(np.linalg.norm(np.asarray(tag["offset_forward_right_mm"],float))<=2,"centering")
        if i!=4:check(np.linalg.norm(np.asarray(tag["mount_forward_left_mm"])-TAGS[i])<2,"mount")
    return c

def project(log,lens,c,run):
    setup(c)
    check(log["source"]==lens["source"]==c["source"] and log["clock"]==CLOCK and log["boot"] and
          log["run_id"]==run and log["schema"]==1 and log["complete"] is True and log["offline_only"] is True
          and not lens["reject"] and log["lens"]==lens_hash(lens) and log["profile"]==lens["profile"]
          and log["camera"]==lens["camera"],"run or sensor identity")
    w,h=log["profile"]["size"]
    events=log["events"]
    check(50<len(events)<=2000,"event count")
    quads=[marks(row,w,h,18.) for row in events]
    field=Bench([q for q in quads if set(GROUND)<=set(q)],lens["rectified_K"])
    ts=[];xyz=[];bad=Counter()
    old=last=prev=-1
    for e,q in zip(events,quads):
        t=stamp(e["sensor_ns"]);seq=stamp(e["seq"]);us=e["exposure_us"]
        check(seq>last and t>old and np.isfinite(us) and us>0 and t+round(us*1000)<=stamp(e["received_ns"])<=stamp(e["saved_ns"]) and e["saved_ns"]>prev,"time order")
        old=t;last=seq;prev=e["saved_ns"]
        error=field.anchor_error(q)
        if us>c["max_exposure_us"]:bad["exposure"]+=1;continue
        if error is None or max(error)>c["max_anchor_mm"]:bad["fixed_marks"]+=1;continue
        points=[field.body(q[i],c[str(i)],2.) if i in q else None for i in (4,6,7)]
        if None in points:bad["moving_marks"]+=1;continue
        ts.append(t+round(us*500));xyz.append(points)
    check(len(ts)>=.85*len(events),"missing tag coverage")
    t=(np.asarray(ts,dtype=np.int64)-ts[0])*1e-9
    check(np.diff(t).min()>0 and np.diff(t).max()<=.036 and np.median(np.diff(t))<=.0251,"frame gaps")
    xy=np.asarray(xyz,float);xy[:,:,1]*=-1
    v=xy[:,1,:2]-xy[:,2,:2]
    a,b=[np.asarray(c[str(i)]["mount_forward_left_mm"]) for i in (6,7)]
    span=np.linalg.norm(a-b)
    err=abs(np.linalg.norm(v,axis=-1)-span)
    check(err.max()<=2*c["tag_bound_mm"],"non-rigid pair")
    yaw=np.unwrap(np.arctan2(v[:,1],v[:,0])-np.arctan2((a-b)[1],(a-b)[0]))
    check(abs(np.degrees(yaw)).max()<=2.,"yaw out of envelope")
    check(np.max(abs(np.degrees(yaw[:,None])+xy[:,1:,2]))<5.,"tag orientation")
    A=(a+b)*.5
    sc,ss=np.cos(yaw),np.sin(yaw)
    centre=xy[:,1:,:2].mean(1)-np.column_stack((A[0]*sc-A[1]*ss,A[0]*ss+A[1]*sc))
    body=np.column_stack((centre,yaw))
    disc=np.column_stack((xy[:,0,:2],-np.unwrap(np.deg2rad(xy[:,0,2]))))
    for data in (body,disc):
        check(np.isfinite(data).all() and np.all(data[:,:2]>[0,-1000]) and np.all(data[:,:2]<[1500,0]),"outside area")
        check(np.max(np.linalg.norm(np.diff(data[:,:2],axis=0),axis=-1)/np.diff(t))<1400,"marker jump")
        check(np.max(abs(np.diff(data[:,2])))<1.3,"ambiguous rotation")
    return t,body,disc,dict(usable=len(t),rejects=dict(bad),max_pair_error_mm=float(err.max()),max_gap_ms=float(np.diff(t).max()*1000))

def local(b,p):
    delta=p[:,:2]-b[:,:2]
    c,s=np.cos(b[:,2]),np.sin(b[:,2])
    return np.column_stack((c*delta[:,0]+s*delta[:,1],c*delta[:,1]-s*delta[:,0]))

def describe(c,case,t,body,disc):
    b=setup(c)
    radius=b["radius_mm"];n=b["plate_n_mm"];tip=b["tip_mm"]
    e=b["puck_bound_mm"];h=b["tag_bound_mm"];assembly=b["assembly_bound_mm"]
    span=np.linalg.norm(np.array(b["6"]["mount_forward_left_mm"])-b["7"]["mount_forward_left_mm"])
    angle=math.asin(2*h/span)
    check(1.65<t[-1]<20,"duration")
    pre=t<.35;post=t>=t[-1]-.4
    for group in (pre,post):
        for data,eps in [(body,h+78*angle),(disc,e)]:
            check(max(np.linalg.norm(data[group,:2]-np.median(data[group,:2],axis=0),axis=1))<=2*eps,"not stationary")
            check(np.ptp(data[group,2])<.1,"rotation at rest")
    p0,p1=[np.median(disc[x,:],0) for x in (pre,post)]
    b0,b1=[np.median(body[x,:],0) for x in (pre,post)]
    x0=b0[0];dr=b1-b0;dy=p1[1]-p0[1];advance=p1[0]-p0[0]
    check(abs(dr[0]-STROKE)<=10 and np.linalg.norm(b0[:2]-[350.,-500.])<=5,"start or travel")
    check(np.max(np.maximum.accumulate(body[:,0])-body[:,0])<4,"backtrack")
    at=lambda pos:float(np.interp(x0+pos,np.maximum.accumulate(body[:,0]),t))
    a,btime=at(70),at(330)
    check(.5<btime-a<5,"middle speed")
    speed=260./(btime-a)
    slope=SLOPES[case["guide"]]
    deviation=body[:,1]-b0[1]-slope*(body[:,0]-x0)
    check(np.max(abs(deviation))<5,"wrong guide or rail slip")
    local_xy=local(body,disc)
    r=np.linalg.norm(disc[:,:2]-body[:,:2],axis=1)
    gap_bound=(r+79)*angle+h+e+assembly
    delta_n=local_xy[:,0]-n
    t_abs=np.abs(local_xy[:,1])
    gt=np.maximum.reduce([t_abs-tip,.15-t_abs,np.zeros_like(t_abs)])
    gap=np.hypot(delta_n,gt)-radius
    # Front segment only. A side-panel brush after the tip is not a retained frontal contact.
    near=(abs(gap)<=gap_bound)&(delta_n>0)
    check(abs(np.median(gap[pre])-GAP)<8 and np.any(near),"no frontal approach")
    start=int(np.flatnonzero(near)[0])
    end=start
    while end+1<len(t) and near[end+1]:end+=1
    static=local(body,np.tile(p0,(len(body),1)))
    approach=np.maximum.accumulate(-static[:,0])
    aiming=np.interp(-n-radius,approach,static[:,1])
    check(abs(aiming-case["target_t_mm"])<5.,"wrong case placement")
    delta=local_xy[end]-local_xy[start]
    raw_t=disc[end,1]-disc[start,1]
    tray_t=body[end,1]-body[start,1]
    spin=(disc[end,2]-disc[start,2])-(body[end,2]-body[start,2])
    flat=near&(t_abs+gap_bound<tip)&(t_abs>gap_bound+.15)
    u=np.flatnonzero(flat&(np.arange(len(t))>=start)&(np.arange(len(t))<=end))
    slip=None
    if len(u)>=5:
        a,z=u[0],u[-1]
        if z-a+1==len(u) and body[z,0]-body[a,0]>30:
            slip=float(local_xy[z,1]-local_xy[a,1]-radius*((disc[z,2]-disc[a,2])-(body[z,2]-body[a,2])))
    return dict(aim_mm=float(aiming),aim_bound_mm=float((n+radius+tip+100)*angle+h+e+assembly),
        mid_speed_mm_s=speed,guide_peak_error_mm=float(abs(deviation).max()),tray_forward_mm=float(dr[0]),
        tray_left_mm=float(dr[1]),tray_peak_yaw_ccw_deg=float(np.max(abs(np.degrees(body[:,2])))),
        yaw_bound_deg=math.degrees(angle),advance_mm=float(advance),advance_bound_mm=2*e,
        passes_200="yes" if advance-2*e>=200 else "no" if advance+2*e<200 else "uncertain",
        disc_left_mm=float(dy),near_start_s=float(t[start]),near_end_s=float(t[end]),near_n=end-start+1,
        near_tray_forward_mm=float(body[end,0]-body[start,0]),return_to_band=bool(near[end+1:].any()),
        centre_drift_mm=float(delta[1]),disc_during_mm=float(raw_t),tray_during_mm=float(tray_t),
        yaw_contribution_mm=float(delta[1]-raw_t+tray_t),flat_surface_slip_proxy_mm=slip,
        near_bound_max_mm=float(gap_bound[near].max()),spin_rel_rad=float(spin))
