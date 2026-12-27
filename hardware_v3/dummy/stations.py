"""Nominal static and manual test positions. Outputs cannot be used as measured labels."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import itertools,math,csv,json
import numpy as np
from hardware_v3.rival.rig import plane_to_pixel,from_homography
from hardware_v3.rival.tracker import CameraPlane
from rival_vision.infer import decode
from .design import HERE,OPTICAL,CENTERS,OFFSETS,SONAR,LIDAR,FEET,shell_at,fit_on_floor,pose,START

WIDTH,HEIGHT=1920,1080


def ideal_camera():
    # Reuse the front field fit points, but do not synthesize a replacement
    # for the measured front.json. The tracker works in forward/right.
    centers={"front":OPTICAL["front"][:3]}
    h=plane_to_pixel(width=WIDTH,height=HEIGHT,centers=centers,plane_z_mm=17)
    with (HERE.parent/"field"/"stock_d54.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["camera"]=="front" and r["usage"]=="fit"]
    assert len(rows)==4
    xy=np.array([[float(r["x_forward_mm"]),-float(r["y_left_mm"]),1.] for r in rows])
    p=xy@h.T
    cal=from_homography(h,[WIDTH,HEIGHT],p[:,:2]/p[:,2:],17.)
    return CameraPlane("front",cal,centers["front"])


def body_points(marker):
    pieces=list(shell_at(marker).values())+list(FEET)
    xyz=[p for a,b,c,d,e,f in pieces for p in itertools.product([a,b],[c,d],[e,f])]
    xyz.extend((x,y,z) for y in (-47.5,-42.5,42.5,47.5) for x,z in ((110,210),(133,210),(110,240)))
    return np.asarray(xyz)


def project(xyz,camera="front"):
    x,y,h,tilt=OPTICAL[camera]
    q=np.asarray(xyz,dtype=float)-[x,y,h]
    s,c=math.sin(math.radians(tilt)),math.cos(math.radians(tilt))
    depth=q[:,0]*c-q[:,2]*s
    if np.any(depth<=0):raise ValueError("behind lens")
    fx=WIDTH/2/math.tan(math.radians(51))
    fy=HEIGHT/2/math.tan(math.radians(33.5))
    return np.stack([WIDTH/2-fx*q[:,1]/depth,HEIGHT/2+fy*(-q[:,2]*c-q[:,0]*s)/depth],1)


def screen(camera,d,left,marker):
    points=body_points(marker)+[d,left,0.]
    uv=project(points)
    xmin,ymin=uv.min(axis=0)
    xmax,ymax=uv.max(axis=0)
    u,v=project([[d,left,0]])[0]
    fake=dict(camera="front",time_s=0.,image_size_px=[WIDTH,HEIGHT],detector_size_px=[320,192],
              contact_type="center",contact_uv=[float(u),float(v)],confidence=1.,contact_confidence=1.,
              bbox_xyxy=list(map(float,(xmin,ymin,xmax,ymax))))
    try:
        obs=camera.project(fake,(1500.,1000.,0.))
        assert np.linalg.norm(obs.xy-[1500+d,1000-left])<.10
        status="geometry_pass"
    except ValueError as ex:
        status=str(ex)
    # Feed exact synthetic keypoint and box through the detector decoder too.
    # It has its own stricter two-cell image border before CameraPlane.
    xy=np.array([u,v])*[320/WIDTH,192/HEIGHT]
    bbox=np.array([xmin,ymin,xmax,ymax])*np.tile([320/WIDTH,192/HEIGHT],2)
    i,j=np.clip(np.floor(xy/8).astype(int),0,[39,23])
    field=np.zeros((1,7,24,40),dtype=np.float32)
    field[0,0]=-20.
    field[0,:,j,i]=np.r_[20.,xy/8-[i,j],(bbox-np.tile(xy,2))/8]
    candidates=decode(field,"front",0.,WIDTH,HEIGHT,.45)
    if not candidates:combined="decoder_reject"
    else:
        try:
            out=camera.project(candidates[0],(1500.,1000.,0.))
            assert np.linalg.norm(out.xy-[1500+d,1000-left])<.1
            combined="geometry_pass"
        except ValueError as ex:
            combined=str(ex)
    return dict(status=combined,tracker_only=status,top_px=round(ymin,2),bottom_px=round(ymax,2),
                left_px=round(xmin,2),right_px=round(xmax,2))


def station(camera,d,left):
    x,y=pose(d,left)
    assert fit_on_floor(x,y)
    gap=d-294
    a=screen(camera,d,left,260)
    b=screen(camera,d,left,240)
    entry=dict(station=f"X{d:g}_L{left:+g}",world_x_mm=x,world_y_mm=y,
               dx_forward_mm=d,dy_left_mm=left,front_plane_gap_mm=gap,
               shortest_body_mm=round(math.hypot(gap,max(0,abs(left)-294)),3),
               side_overlap_mm=max(0,294-abs(left)),floor_front_x_mm=x-147,
               sonar_axis_mm=d-147-SONAR[0] if abs(left-SONAR[1])<=147 else None,
               optional_ray_mm=d-147-LIDAR[0] if abs(left-LIDAR[1])<=147 else None)
    for tag,values in ((260,a),(240,b)):
        entry.update({f"tag{tag}_{k}":v for k,v in values.items()})
    return entry


def motions():
    for label,line in [
            ("approach",[(1150,500),(800,500),(1150,500)]),
            ("lateral",[(800,260),(800,740),(800,260)]),
            ("lateral_full",[(1030,260),(1030,740),(1030,260)])]:
        for i,(sec,p) in enumerate(zip((0.,1.25,3.,4.75,8.5), [line[0],*line,line[-1]])):
            x,y=p
            assert fit_on_floor(x,y)
            yield dict(mode="hand_dummy",test=label,t_plan_s=sec,
                    endpoint=("hold_begin","depart","reverse","return","hold_end")[i],
                    ID4_x=START[0],ID4_y=START[1],ID6_x=x,ID6_y=y,
                    dx_forward_mm=x-START[0],dy_left_mm=START[1]-y,
                    X_strip_gap_mm=x-START[0]-294,Y_strip_mm=y)


def write_table(filename,rows):
    with (HERE/filename).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    c=ideal_camera()
    entries=[station(c,d,l) for d in CENTERS for l in OFFSETS]
    write_table("stations.csv",entries)
    template=[dict(sample=row["station"],image="",visibility="",id4_x_mm="",id4_y_mm="",id4_cw_deg="",
                id6_x_mm="",id6_y_mm="",id6_cw_deg="",measured_tag_mm="",surface="",
                source="",station_ref=row["station"],own_depth_mm="",own_width_mm="",
                dummy_depth_mm="",dummy_width_mm="") for row in entries]
    write_table("measurement_template.csv",template)
    write_table("range_template.csv",[dict(sample="",sensor=k,origin_forward_mm="",origin_left_mm="",
                origin_z_mm="",beam_left_deg="",status="",range_mm="") for k in ("sonar","lidar")])
    write_table("hand_plan.csv",list(motions()))
    step=range(344,1101)
    stats={}
    for marker in (260,240):
        sweep=[(d,screen(c,d,0,marker)) for d in step]
        values=[d for d,s in sweep if s["status"]=="geometry_pass"]
        tracker=[d for d,s in sweep if s["tracker_only"]=="geometry_pass"]
        stats[str(marker)]=dict(first_centered_dx_mm=min(values),last_centered_dx_mm=max(values),
            first_centered_gap_mm=min(values)-294,last_centered_gap_mm=max(values)-294,
            tracker_only_dx_mm=[min(tracker),max(tracker)],
            gaps_in_interval=len(range(min(values),max(values)+1))-len(values),
            pass_stations=sum(r[f"tag{marker}_status"]=="geometry_pass" for r in entries))
    out=dict(synthetic_only=True,width=WIDTH,height=HEIGHT,target_center_dx_mm=[344,1100],
             station_count=len(entries),intervals=stats)
    (HERE/"projection.json").write_text(json.dumps(out,indent=2)+"\n","utf8")
    print(out)


if __name__=="__main__":main()
