"""CPU geometry sensitivity check against the mounted light CAD. Lengths in mm unless noted."""
from pathlib import Path
import xml.etree.ElementTree as ET
import argparse
import hashlib
import json
import math
import numpy as np
import mujoco as mj
from .simulation import ROOT, original_mjcf, R, MU_G
from .fit import require

VARIANTS = ("stock300", "box294", "panels294")
HERE = Path(__file__).resolve().parent
MU = .32


def profile():
    """Read the actual end vertices of the front right half panel at the lower edge."""
    folder = HERE.parent/"bench"/"vision_holdout"
    manifest = json.loads((folder/"parts.json").read_text("utf8"))
    sha = hashlib.sha256((ROOT/manifest["source"]).read_bytes()).hexdigest()
    require(sha == manifest["sha256"], "CAD changed; regenerate tessellation")
    geo = json.loads((HERE.parent/"mechanical"/"geometry_light.json").read_text("utf8"))
    with np.load(folder/"mesh.npz") as cache:
        vertices = cache["xyz"].astype(float)
        faces = cache["faces"]
    h = geo["outer_mm"]/2
    low = geo["skirt_gap_mm"]
    offset = count = 0
    for solid in manifest["solids"]:
        tris = faces[offset:offset+solid["faces"]]
        offset += len(tris)
        if solid["material"] != 0:
            continue
        p = vertices[tris].reshape(-1,3).round(3)
        radial = np.sort(np.abs(p[:,:2]),axis=1)
        # The miter is slightly offset, so radial[:,1] is always the normal.
        q = np.unique(radial[p[:,2]==low],axis=0)
        require(q.shape==(4,2) and np.allclose(q,[[.15,144],[.15,147],[143.8,144],[146.8,147]]),
                "unexpected lower edge; review CAD profile")
        require(p[:,2].max()==49 and 145.25 in radial[:,1] and radial[:,1].min()==138.5,
                "panel relief changed")
        count += 1
    require(count==8 and h==147 and low==3, "expected 8 light halves")
    gap,inner = q[0]
    tip,outer = q[-1]
    return dict(source=manifest["source"],sha256=sha, half_xy=q[[0,1,3,2],::-1].tolist(),
                full_width=2*h, face_span=2*tip, face_material=2*(tip-gap), mid_gap=2*gap,
                corner_setback=h-tip, corner_gap=math.sqrt(2)*(h-tip),
                nominal_thickness=outer-inner, thinnest_skin=h-145.25, rib_depth=h-138.5,
                panel_z=[low,49], nominal_piece_center=h+1000*R,
                seam_center=h+math.sqrt((1000*R)**2-gap**2))


def width_mjcf(variant="box294", cad=None):
    require(variant in VARIANTS, "unknown width")
    original = original_mjcf()
    if variant=="stock300":
        return original
    cad = cad or profile()
    root = ET.fromstring(original)
    h = cad["full_width"]/2000
    if variant=="panels294":
        asset = ET.SubElement(root,"asset")
        z0,z1 = cad["panel_z"]
        for i in range(8):
            points = []
            for z in (z0,z1):
                for x,y in cad["half_xy"]:
                    y *= 1 if i%2 else -1
                    for _ in range(i//2):
                        x,y = -y,x
                    points.extend([x/1000,y/1000,(z-(z0+z1)/2)/1000])
            ET.SubElement(asset,"mesh",name=f"panel{i}",vertex=" ".join(map(str,points)))
    for car in ("red","white"):
        body = root.find(f"./worldbody/body[@name='{car}']")
        geom = body.find("geom")
        require(geom.attrib["size"].split()==[".15",".15",".030"],"source car geometry changed")
        if variant=="box294":
            geom.set("size",f"{h} {h} .030")
            continue
        mass = float(geom.attrib["mass"])
        ix = mass/3*(h*h+((z1-z0)/2000)**2)
        iz = mass/3*2*h*h
        body.remove(geom)
        ET.SubElement(body,"inertial",pos="0 0 0",mass=str(mass),diaginertia=f"{ix} {ix} {iz}")
        dz = (z1+z0)/2000-float(body.attrib["pos"].split()[2])
        for i in range(8):
            ET.SubElement(body,"geom",name=f"{car}_panel{i}",type="mesh",mesh=f"panel{i}",
                          pos=f"0 0 {dz}",friction=geom.attrib["friction"])
    return ET.tostring(root, encoding="unicode")


def drive(m,d,target):
    # Same planar floor as simulation.apply_floor, allowing the segmented body count.
    v = d.qvel[4:].reshape(32,3)
    f = d.qfrc_applied[4:].reshape(32,3)
    dt = m.opt.timestep
    kg = m.body_mass[3:]
    speed = np.linalg.norm(v[:,:2],axis=1)
    f[:,:2] = -v[:,:2]*(kg*np.minimum(1/dt,MU*MU_G/np.maximum(speed,1.e-8)))[:,None]
    limit = MU*kg*MU_G*2*R/3
    f[:,2] = np.clip(-v[:,2]*(.5*kg*R**2)/dt,-limit,limit)
    error = np.array([target,0.])-d.qvel[:2]
    d.qfrc_applied[:2] = m.body_mass[1]*error*min(1/.035,1.8/max(np.linalg.norm(error),1.e-8))


def run(m,start):
    require(m.nq==m.nv==100 and m.body(3).name=="disc0" and m.opt.timestep==.005, "field changed")
    d = mj.MjData(m)
    d.qpos[:4] = [.600,1.,2.80,.20]
    q = d.qpos[4:].reshape(32,3)
    for i in range(32):
        q[i,:2] = (1.85+.105*(i%8),.52+.30*(i//8))
    n = len(start)
    q[:n,:2] = np.array(start)/1000
    mj.mj_forward(m,d)
    require(d.ncon==0, "overlapping start")
    touched = set()
    for t in range(420):
        drive(m,d,.32 if t<300 else 0.)
        mj.mj_step(m,d)
        if d.ncon:
            pairs = m.geom_bodyid[d.contact.geom]
            hits = pairs[pairs[:,0]==1,1].tolist()+pairs[pairs[:,1]==1,0].tolist()
            touched.update(i-3 for i in hits if i>=3)
    require(all(i<n for i in touched) and np.all(np.isfinite(q)), "invalid rollout")
    delta = q[:n,:2]*1000-start
    return dict(car_end_mm=(d.qpos[:2]*1000).round(3).tolist(),direct_ids=sorted(touched),
                delta_xy_mm=delta.round(3).tolist(),
                miss_ids=np.flatnonzero(np.linalg.norm(delta,axis=1)<1.).tolist(),
                advance200_ids=np.flatnonzero(delta[:,0]>=200.).tolist(),
                residual_max_mm_s=round(float(np.max(np.abs(d.qvel[4:].reshape(-1,3)[:,:2]))*1000),5))


def cases():
    for y in (0,144,146.8,147,148.5,150,152,153,154,155,156,157,158,159,160,161,162,
              168,174,178,179,180,180.4,180.6,181,182.5,183.4,183.6,-148.5,-156,-181):
        yield "edge",y,[[900,1000+y]]
    for rows in (1,3):
        for shift in (0,4,5,6,7,8,10,11,12,13,14,15,16,17,18,24,30,38,39,40,41,42):
            yield f"row{rows}",shift,[[900+69*r,1000+shift+71*c] for r in range(rows) for c in range(-2,3)]


def evaluate():
    cad = profile()
    xml = {k:width_mjcf(k,cad) for k in VARIANTS}
    models = {k:mj.MjModel.from_xml_string(v) for k,v in xml.items()}
    results = []
    summary = {}
    for kind,offset,points in cases():
        data = {name:run(m,points) for name,m in models.items()}
        results.append(dict(case=kind,offset_mm=offset,initial_xy_mm=points,results=data))
        for name,r in data.items():
            out = summary.setdefault(kind,{}).setdefault(name,
                        dict(pieces=0,direct=0,miss=0,advance200=0,total_dx_mm=0.))
            out["pieces"] += len(points)
            out["direct"] += len(r["direct_ids"])
            out["miss"] += len(r["miss_ids"])
            out["advance200"] += len(r["advance200_ids"])
            out["total_dx_mm"] = round(out["total_dx_mm"]+sum(p[0] for p in r["delta_xy_mm"]),3)
    return dict(engine=f"MuJoCo CPU {mj.__version__}",source="simulation_only",cad_mm=cad,
                xml_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in xml.items()},
                setup=dict(dt_s=.005,floor_mu=MU,drive_m_s=.32,drive_s=1.5,stop_s=.6,
                           disk_mass_kg=.030,car_mass_kg=1.8,car_initial_mm=[600,1000]),
                summary=summary,cases=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--export-box",type=Path,help="new .xml path, fixed 38-geom field")
    opts = p.parse_args()
    if opts.export_box:
        xml = width_mjcf()
        m = mj.MjModel.from_xml_string(xml)
        require(m.ngeom==38 and m.nv==100 and opts.export_box.suffix.lower()==".xml", "invalid export")
        with opts.export_box.open("x",encoding="utf8",newline="") as f:
            f.write(xml)
        if opts.out is None:
            return
    report = evaluate()
    if opts.out:
        opts.out.write_text(json.dumps(report,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
