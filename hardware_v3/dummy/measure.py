"""Static, offline only. Convert measured placements to rival_vision labels and inspect range returns."""
import csv,json,os,argparse,math
from pathlib import Path
from collections import defaultdict
from .design import FIELD
import numpy as np
from hardware_v3.stop.geometry import gaps,rotation


def require(ok,msg):
    if not ok:raise ValueError(msg)


def values(row,*keys):
    try:a=np.array([float(row[k]) for k in keys],float)
    except (ValueError,TypeError,KeyError) as e:raise ValueError("missing measured field "+str(keys)) from e
    require(np.isfinite(a).all(),"invalid number")
    return a


def table(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),"bad headers")
        rows=list(reader)
    require(rows and all(None not in r and None not in r.values() for r in rows),"missing/extra cells")
    return rows


def footprint(r,name,marker):
    x,y,a=values(r,marker+"_x_mm",marker+"_y_mm",marker+"_cw_deg")
    size=values(r,name+"_depth_mm",name+"_width_mm")
    require(np.all(size>0) and np.all(size<500),"invalid exterior")
    p=np.array([x,y,math.radians(a)])
    half=np.abs(rotation(p[2]))@(size/2)
    require(np.all(p[:2]>=half) and np.all(p[:2]+half<=FIELD),"outside reference area")
    return p,size


def relative(own,target):
    """World +Y down to camera +y left."""
    local=rotation(-own[2])@(target[:2]-own[:2])
    return [float(local[0]),float(-local[1])]


def ray_distance(own,dummy,size,origin_left,beam_left):
    """Horizontal forward ray against a yawed rectangle. None means on-axis miss."""
    theta=own[2]-math.radians(beam_left)
    v=rotation(-dummy[2])@np.array([math.cos(theta),math.sin(theta)])
    o=rotation(-dummy[2])@(own[:2]+rotation(own[2])@[origin_left[0],-origin_left[1]]-dummy[:2])
    low,high=0.,math.inf
    for k,h in enumerate(size/2):
        if abs(v[k])<1.e-10:
            if abs(o[k])>h:return None
        else:
            a,b=sorted(((-h-o[k])/v[k],(h-o[k])/v[k]))
            low=max(low,a); high=min(high,b)
    if high<low:return None
    require(low>0,"sensor inside target")
    return float(low)


def assess(samples,returns=None):
    """One row per static placement. Never invent a label from a planned station."""
    placements={};labels=[];refs={};seen=set()
    for r in table(samples):
        key=r["sample"].strip()
        require(key and key not in placements and r["source"]=="measured","need unique measured placement")
        own,sa=footprint(r,"own","id4")
        visibility=r["visibility"]
        require(visibility in ("full","clipped","absent","range_only"),"inspect actual visibility first")
        require(bool(r["image"].strip())==(visibility!="range_only"),"missing image or wrong visibility")
        xyz=dict(sample=key,visibility=visibility,surface=r["surface"],station_ref=r["station_ref"])
        if visibility!="absent":
            dummy,sb=footprint(r,"dummy","id6")
            height=float(values(r,"measured_tag_mm")[0])
            require(210<=height<=280 and r["surface"].strip(),"target surface and measured tag height")
            gap=float(gaps(own,dummy,sa,sb)[0])
            require(gap>0,"target already overlaps car")
            f,left=relative(own,dummy)
            xyz.update(x_forward_mm=f,y_left_mm=left,clearance_mm=gap,tag_mm=height,
                       relative_cw_deg=math.remainder(math.degrees(dummy[2]-own[2]),360.))
            refs[key]=own,dummy,sb
        else:
            require(not any(r[k].strip() for k in ("id6_x_mm","id6_y_mm","id6_cw_deg")),"empty frame has target pose")
            f=left=""
        if visibility!="range_only":
            im=(Path(samples).resolve().parent/r["image"]).resolve()
            require(im.is_file() and im.stat().st_size>0 and im not in seen,"missing/duplicate image")
            seen.add(im)
            labels.append(dict(image=str(im),camera="front",visibility=visibility,x_forward_mm=f,y_left_mm=left))
        placements[key]=xyz
    details=[]
    stats=defaultdict(list)
    for r in (table(returns) if returns else []):
        k=r["sample"].strip()
        require(k in refs and r["sensor"] in ("sonar","lidar"),"unknown sensor or target")
        own,dummy,size=refs[k]
        ox,oy,z,angle=values(r,"origin_forward_mm","origin_left_mm","origin_z_mm","beam_left_deg")
        require(3<z<210,"ray outside flat target height")
        exp=ray_distance(own,dummy,size,(ox,oy),angle)
        require(r["status"] in ("return","missing","masked"),"bad sensor status")
        measured=None
        if r["status"]=="return":
            measured=float(values(r,"range_mm")[0])
            require(measured>0,"invalid return")
        else:require(not r["range_mm"].strip(),"missing/occluded reading must be blank")
        error=measured-exp if measured is not None and exp is not None else None
        v=dict(sample=k,sensor=r["sensor"],surface=placements[k]["surface"],status=r["status"],
               beam_left_deg=angle,ray_expected_mm=exp,observed_mm=measured,residual_mm=error)
        details.append(v)
        stats[(r["sensor"],v["surface"])].append(v)
    groups=[]
    for (sensor,surface),rows in stats.items():
        residual=[v["residual_mm"] for v in rows if v["residual_mm"] is not None]
        groups.append(dict(sensor=sensor,surface=surface,rows=len(rows),compared=len(residual),
                  returned_off_axis=sum(v["observed_mm"] is not None and v["ray_expected_mm"] is None for v in rows),
                  masked=sum(v["status"]=="masked" for v in rows),
                  missing_on_axis=sum(v["status"]=="missing" and v["ray_expected_mm"] is not None for v in rows),
                  median_residual_mm=float(np.median(residual)) if residual else None,
                  p95_abs_mm=float(np.percentile(np.abs(residual),95)) if residual else None))
    return dict(placements=list(placements.values()),range_by_surface=groups,returns=details),labels


def run(samples,returns,out):
    report,labels=assess(samples,returns)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    if labels:
        with (out/"labels.csv").open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(labels[0]))
            w.writeheader()
            for r in labels:
                try:rel=os.path.relpath(r["image"],out)
                except ValueError:rel=r["image"]
                w.writerow({**r,"image":rel})
    (out/"static.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n","utf8")
    return len(report["placements"]),len(report["returns"]),len(labels)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--returns",type=Path)
    a=p.parse_args()
    print("placements, beams, labels",run(a.samples,a.returns,a.out))
