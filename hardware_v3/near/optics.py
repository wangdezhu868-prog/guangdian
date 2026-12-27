"""Homogeneous clipping for projected triangle shadows and disk visibility."""
from geometry import *
import csv,json
from shapely.geometry import Point,Polygon,LineString,box as rect
from shapely import union_all,get_parts

W,H=1920,1080
FX,FY=960/math.tan(math.radians(51)),540/math.tan(math.radians(33.5))
R=33.5
LIMIT=rect(147,-1700,3000,1700)
TESTS=dict(M31=("M31","M31"),N45=("N45","N45"),D54=("D54","D54"),D54_main=("D54","M31"))

def ray(x,y,z,cam):
    cx,cy,h,t=cam
    a=math.radians(t)
    den=(x-cx)*math.cos(a)+(h-z)*math.sin(a)
    return 960-FX*(y-cy)/den,540+FY*((h-z)*math.cos(a)-(x-cx)*math.sin(a))/den

def coverage(cam,z=17,hfov=102,vfov=67):
    x,y,h,t=cam
    near=x+(h-z)/math.tan(math.radians(t+vfov/2))
    far=x+(h-z)/math.tan(math.radians(t-vfov/2)) if t>vfov/2 else None
    def yl(xv,sig):
        a=math.radians(t)
        return y+sig*math.tan(math.radians(hfov/2))*((xv-x)*math.cos(a)+(h-z)*math.sin(a))
    b=far if far else 3400
    return Polygon([(near,yl(near,-1)),(near,yl(near,1)),(b,yl(b,1)),(b,yl(b,-1))]),near,far

def clip(projected,dist):
    # Each row contains [u, v, w] with ground coordinates u/w, v/w.
    # Clip in homogeneous space so an object crossing the lens height
    # cannot produce a reflected shadow across the horizon.
    poly=list(np.column_stack((projected,dist)))
    for j in range(3,3+dist.shape[1]):
        if len(poly)<3: return []
        nxt=[]
        a=poly[-1]
        for b in poly:
            if (a[j]<0)!=(b[j]<0):
                nxt.append(a+(b-a)*(a[j]/(a[j]-b[j])))
            if b[j]>=0: nxt.append(b)
            a=b
        poly=nxt
    return [(p[0]/p[2],p[1]/p[2]) for p in poly]

def shadows(mesh,cam,z=17):
    cx,cy,h,t=cam
    g=mesh.astype(np.float64)
    x,y,w=g[:,:,0],g[:,:,1],h-g[:,:,2]
    u=(x-cx)*(h-z)+cx*w
    v=(y-cy)*(h-z)+cy*w
    coords=np.stack((u,v,w),-1)
    mask=np.stack((w-.00001,h-z-w,u-147*w,3000*w-u,v+1700*w,1700*w-v),-1)
    valid=(mask.max(axis=1)>=0).all(axis=-1)
    polys=[]
    for p,d in zip(coords[valid],mask[valid]):
        result=p[:,:2]/p[:,2:] if d.min()>=0 else clip(p,d)
        if len(result)<3:continue
        poly=Polygon(result)
        if poly.area>1e-6:polys.append(poly.buffer(0))
    return union_all(polys,grid_size=.0001)

def select(meshes,variant,cam):
    ordinary=[];keep=[]
    for k,v in meshes.items():
        if k.startswith("sonar_"):keep.append(v)
        elif k.startswith("light_") or k.startswith(variant+"_"):
            if k==variant+"_camera_"+cam: continue
            ordinary.append(v)
    return np.concatenate(ordinary),np.concatenate(keep)

def area_pct(obj,disc):
    return round(100*obj.intersection(disc).area/disc.area,3)

def limit(obj):
    return None if obj.is_empty else round(obj.bounds[2],4)

def rounded(v):
    return round(v,4) if v is not None else None

def evaluate(archive,label,sweep):
    var,key=TESTS[label]
    cam=ANG[key]
    x0,y0,h,t=cam
    extent,near,far=coverage(cam)
    _,ng,fg=coverage(cam,0)
    raw,sonar=select(archive,var,key)
    body=shadows(raw,cam)
    optional=shadows(sonar,cam)
    screen=body.union(optional)
    seen=extent.difference(screen)
    center=Point(180.5,0)
    touch=center.buffer(R,quad_segs=128)
    points=[]
    for x in (163,168,175,180.5,185,190,195,200,205,215,225,250,260,280,335,460,600,700,740,840,950,1100,1200,1250,1500,1950,2500):
        for y in (0,-80,80,-120,120,-147,147,-180,180,-250,250):
            disc=Point(x,y).buffer(R,quad_segs=128)
            u,v=ray(x,y,17,cam)
            pct=area_pct(seen,disc)
            center_seen=seen.covers(Point(x,y))
            if x==180.5 and abs(y)<=147:points.append(pct)
            sweep.append([label,x,y,round(u,2),round(v,2),center_seen,area_pct(extent,disc),area_pct(body,disc),
                          area_pct(screen,disc),pct,"","",""])
    # Use only the continuous interval containing x=300. In particular,
    # exclude a stray mathematical boundary on the clipped x=147 plane.
    line=LineString([(147,0),(3000,0)])
    l,=[p for p in get_parts(seen.intersection(line)) if p.covers(Point(300,0))]
    assert seen.buffer(.001).covers(Point(l.bounds[0]+R,0).buffer(R,quad_segs=128))
    # Tolerance sweep changes optical axis and effective post-crop FOV only.
    drift=[]
    for error,vfov in [(-1,67),(1,67),(0,63),(-1,63),(-2,61)]:
        e,n,f=coverage((x0,y0,h,t+error),vfov=vfov)
        obj=e.difference(screen)
        drift.append(dict(pitch_offset_deg=error,vfov_deg=vfov,center=bool(obj.covers(center)),near=rounded(n),far=rounded(f),
                          area_180_5_pct=area_pct(obj,touch)))
    fcheck={}
    with (ROOT.parent/"electronics"/"rig_targets.csv").open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            if row["camera"]!="front": continue
            x,y=float(row["x_forward_mm"]),float(row["y_left_mm"])
            u,v=ray(x,y,17,cam)
            fcheck[row["marker"]]=dict(edge_margin_px=round(min(u,v,W-u,H-v),1),inside=bool(seen.covers(Point(x,y))))
    return dict(optical_center_mm=[x0,y0,h],pitch_deg=t,chess_fov_center_mm=[rounded(near),rounded(far)],
                ground_fov_center_mm=[rounded(ng),rounded(fg)],near_axis_after_solids_mm=rounded(l.bounds[0]),
                near_whole_disc_axis_mm=rounded(l.bounds[0]+R),max_visible_top_z_at_950_mm=rounded(h-(950-x0)*math.tan(math.radians(t-33.5))),
                axis_at_17mm=rounded(x0+223/math.tan(math.radians(t))),axis_at_ground_mm=rounded(x0+240/math.tan(math.radians(t))),
                ideal_uv_touch_px=[round(v,2) for v in ray(180.5,0,17,cam)],
                visible_center=bool(seen.covers(center)),touch_visible_pct=area_pct(seen,touch),worst_of_7_touch_pct=min(points),
                max_mechanical_shadow_x_mm=limit(body),max_including_sonar_mm=limit(screen),
                obscured_fov_mm2=rounded(extent.intersection(screen).area),front_original_calibration=fcheck,
                optical_tolerance=drift)

def main():
    with np.load(ROOT/"sight_mesh.npz") as z: parts={k:z[k] for k in z}
    sweep=[]
    result={}
    for label in TESTS:
        r=evaluate(parts,label,sweep)
        result[label]=r
        print(label,{k:v for k,v in r.items() if k not in ("front_original_calibration","optical_tolerance")},flush=True)
    assert result["M31"]["touch_visible_pct"]==0 and result["N45"]["touch_visible_pct"]>69
    assert result["D54"]["touch_visible_pct"]>90
    with (ROOT/"sweep.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow("camera,x_forward_mm,y_left_mm,ideal_u,ideal_v,center_visible,fov_area_pct,solid_shadow_pct,with_sonar_shadow_pct,usable_area_pct,measured_seen,correct_class,notes".split(","))
        writer.writerows(sweep)
    (ROOT/"optics.json").write_text(json.dumps(dict(frame=[W,H],K=[[FX,0,960],[0,FY,540],[0,0,1]],results=result),indent=2),"utf8")

if __name__=="__main__":main()
