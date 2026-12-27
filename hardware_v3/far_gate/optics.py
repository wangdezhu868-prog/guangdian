"""Projection of 67 mm tops. Millimetres, source snapshots used for audit only."""
import csv
import hashlib
import json
from pathlib import Path
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"strategy_v2"/"results"/"stable294"
R=33.5
Z=17.
CAMERAS={
    # width, height, nominal horizontal/vertical field, downward pitch, eye height
    "W31_HD":(1920,1080,102,67,31,240),
    "W31_full":(4608,2592,102,67,31,240),
    "Std6_full":(4608,2592,66,41,6,240),
    "HQ16":(4056,3040,22.2,16.7,6,240),
    "HQ16_270":(4056,3040,22.2,16.7,6,270),
    "HQ25":(4056,3040,14.4,10.9,6,240),
}
def require(x,why):
    if not x:raise ValueError(why)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def camera(key):
    w,h,a,b,t,z=CAMERAS[key]
    return w,h,w/2/math.tan(math.radians(a/2)),h/2/math.tan(math.radians(b/2)),math.radians(t),z

def project(key,x,y,z=Z):
    w,h,fx,fy,t,height=camera(key)
    c,s=math.cos(t),math.sin(t)
    q=(height-z)*s+x*c
    return w/2-fx*y/q,h/2+fy*((height-z)*c-x*s)/q

def extents(key,d):
    # Top viewed on the camera midline. Rows from the exact near and far edges.
    w,h,fx,fy,t,height=camera(key)
    side=height-Z
    q=side*math.sin(t)+d*math.cos(t)
    span=project(key,d-R,0)[1]-project(key,d+R,0)[1]
    a=math.atan(side/d)
    err=[abs(side/math.tan(a+math.radians(dt))-d) for dt in (-.1,.1)]
    return dict(camera=key,depth_mm=d,incidence_deg=math.degrees(a),
                width_px=2*R*fx/math.sqrt(q*q-(R*math.cos(t))**2),
                height_px=span,mm_per_row=q*q/(fy*side),height_after_640=span*640/w,
                sidewall_px=project(key,d-R,0,0)[1]-project(key,d-R,0,Z)[1],
                abs_pitch01_error_mm=max(err),height_error_per_mm=d/side,
                lateral_blur_px_05ms_1mps=.5*fx/q,
                yaw_deg_to_offset_100=math.degrees(math.atan2(100,d)))

def blocked(x,y,cx,cy,eye,top):
    """Exact segment against an opaque 294 mm square prism; camera (0,0,eye)."""
    if top<Z:return np.zeros(np.broadcast_shapes(np.shape(x),np.shape(y)),dtype=bool)
    a=np.full_like(x, max(0.,(eye-top)/(eye-Z)),dtype=float)
    b=np.ones_like(x,dtype=float)
    for delta,center in ((x,cx),(y,cy)):
        parallel=np.abs(delta)<1.e-10
        t=np.where(parallel,1.,delta)
        lo,hi=(center-147)/t,(center+147)/t
        a=np.maximum(a,np.where(parallel,-np.inf,np.minimum(lo,hi)))
        b=np.minimum(b,np.where(parallel,np.where(np.abs(center)<=147,np.inf,-np.inf),np.maximum(lo,hi)))
    return (a<=b)&(a<1)

def ahead(d,spacing=67.,eye=240.):
    # Collinear rays to the rear disc. Front disc starts at d-spacing-R.
    # A flat 17 mm disc does not block another equal-height top.
    edge=d-spacing+R
    return dict(depth=d,center_spacing=spacing,front_height_to_hide_near_edge_mm=
                eye-(eye-Z)*edge/(d-R),
                front_height_to_hide_center_mm=eye-(eye-Z)*edge/d,
                visible_rear_sidewall_mm=min(Z,(eye-Z)*(d-R-edge)/edge))

def write(name,rows):
    with (HERE/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def sources(tag):
    base=ROOT/tag
    p=base/"data.npz";s=base/"sight.npz"
    raw=sha(p)
    require(raw==json.loads((base/"manifest.json").read_text("utf8"))["sha"],"source")
    sight=json.loads((ROOT/"sight.json").read_text("utf8"))
    require(sha(s)==sight["source"][tag],"labels")
    require(sha(ROOT.parents[1]/"stable294_sight.py")==sight["code"],"population code")
    with np.load(s,allow_pickle=False) as f:
        score=f["mid_actual"][:,1]
        keep=f["mid_home"]&f["mid_ok"]&(score>=4)
        hit=int((keep&(f["mid_tracked"][:,1]>3.5)).sum())
    with np.load(p,allow_pickle=False) as f:
        side=f["side"][keep].astype(int)
        pos=f["mid_position"][keep,0]
        col=f["color"][keep]
        val=f["value"][keep]
        mm=f["first_mm"][keep,-1].astype(float)
        width=mm[:,4:].reshape(-1,32,2)
        require(abs(width-pos*1000).max()<.501,"positions differ")
        cars=mm[:,:4].reshape(-1,2,2)
        car=cars[np.arange(len(side)),side]
        rival=cars[np.arange(len(side)),1-side]
        x,y=pos[:,:,0],pos[:,:,1]
        target=((y>.7335)&(y<1.2665)&np.where(col==1,(x>.0335)&(x<.3665),
                (x>2.6335)&(x<2.9665))&(col!=side[:,None]+1))
        require(np.array_equal((target*val).sum(1),score[keep]),"score")
        i,j=np.nonzero(target)
        sign=(1-2*side[i])
        dx,dy=(pos[i,j]*1000-car[i]).T
        rx,ry=(rival[i]-car[i]).T
        points=np.stack([i,sign*dx-116,-sign*dy,sign*rx-116,-sign*ry,val[i,j]],1)
        require(points[:,1].min()>0,"face convention")
    return points,dict(domain=tag,starts=len(side),tracked=hit,red=int((side==0).sum()),
                       pieces=len(i),source=sha(s),raw_npz=raw,selection_code=sight["code"])

def geometry(points,n):
    i,x,y,rx,ry,v=points.T
    i=i.astype(int)
    # Uniform object-space sampling of a horizontal circular top.
    a=np.arange(-10,11)*R/10
    xx,yy=np.meshgrid(a,a)
    ok=xx**2+yy**2<=R**2
    X,Y=x[:,None]+xx[ok],y[:,None]+yy[ok]
    fwd=np.maximum(np.abs(x+116),abs(y))-147
    lateral=np.minimum(np.abs(x+116),abs(y))
    seen=(fwd>0)&(lateral<=.90040404*fwd)&(fwd**2+lateral**2<=1350**2)
    table=[];yaw_table=[]
    for key in CAMERAS:
        w,h,fx,fy,t,eye=camera(key)
        u,z=project(key,X,Y)
        inside=(u>=0)&(u<w)&(z>=0)&(z<h)
        v_span=project(key,x-R,y)[1]-project(key,x+R,y)[1]
        if key in ("HQ16","HQ25"):
            clear=~blocked(X,Y,rx[:,None],ry[:,None],eye,140)
            for yaw in (-2,-1,0,1,2):
                ang=math.radians(yaw)
                c,s=math.cos(ang),math.sin(ang)
                u1,v1=project(key,c*X+s*Y,-s*X+c*Y)
                visible=((u1>=0)&(u1<w)&(v1>=0)&(v1<h)&clear).mean(1)>=.9
                yaw_table.append(dict(camera=key,yaw_deg=yaw,opaque_height_mm=140,
                    pieces=int(visible.sum()),cases=int((np.bincount(i,weights=v*visible,minlength=n)>=4).sum())))
        for height in (0,60,140,240):
            occ=blocked(X,Y,rx[:,None],ry[:,None],eye,height)
            fraction=(inside&~occ).mean(1)
            valid=fraction>=.90
            def gate(mask):
                return int((np.bincount(i,weights=v*mask,minlength=n)>=4).sum())
            table.append(dict(camera=key,opaque_height_mm=height,pieces=len(i),
                              top_at_least90=int(valid.sum()),near_complete_cases=gate(valid),
                              cases_with_at_least_8_rows=gate(valid&(v_span>=8)),
                              cases_with_at_least_16_rows=gate(valid&(v_span>=16)),
                              cases_with_at_least_24_rows=gate(valid&(v_span>=24)),
                              centerline_span_p10_p50_p90=np.round(np.percentile(v_span,[10,50,90]),3).tolist()))
    return dict(trials=n, sample_count=int(ok.sum()),sim_direct=int(seen.sum()),
                eye_to_top_depth_min_p50_max=np.round(np.percentile(x,[0,50,100]),2).tolist(),
                top_slant_min_p50_max=np.round(np.percentile(np.sqrt(x*x+y*y+223**2),[0,50,100]),2).tolist(),
                cases=table,yaw_about_optical_center=yaw_table)

def main():
    write("profiles.csv",[extents(k,d) for k in CAMERAS for d in (2050,2200,2400,2500,2600,2750)])
    write("front_row.csv",[ahead(d,s) for d in (2100,2400,2700) for s in (67,72,100,134)])
    if "--archive" in sys.argv:
        points=[];manifest=[];n=0
        for tag in ("fixed","noise"):
            p,meta=sources(tag);p[:,0]+=n
            points.append(p);manifest.append(meta);n+=meta["starts"]
        q=geometry(np.concatenate(points),n)
        q["domains"]=manifest
        require(n==602 and sum(x["tracked"] for x in manifest)==7,"audit population")
        (HERE/"archive.json").write_text(json.dumps(q,indent=2,allow_nan=False),"utf8")
        print(q["trials"],q["sim_direct"],q["eye_to_top_depth_min_p50_max"])
    print("profiles ready")

if __name__=="__main__":
    main()
