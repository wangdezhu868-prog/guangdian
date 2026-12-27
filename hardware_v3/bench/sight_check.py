"""Lens model plus ray-footprint occlusion from STEP. No camera or GPU."""
from pathlib import Path
import csv, math, json
import numpy as np
from shapely.geometry import Polygon,Point,box
from shapely.ops import unary_union
from build_bench import ROOT,load,turn
import trimesh
import manifold3d as mf

T=ROOT/"targets"
MECH=ROOT.parent/"mechanical"/"light"
W,H=1920,1080
fx=960/math.tan(math.radians(51))
fy=540/math.tan(math.radians(33.5))
a=math.radians(31)
si,co=math.sin(a),math.cos(a)


def uv(x,y,z):
    dx=x-116
    h=240-z
    den=co*dx+si*h
    return 960-fx*y/den,540+fy*(h*co-dx*si)/den


def physical(shapes):
    # Exact polygon projection of tessellated static parts onto chess-top
    # plane, excluding lens itself and objects entirely behind the pupil.
    polygons=[]
    z=17.
    for s in shapes:
        b=s.BoundingBox()
        if b.xmax<=116 or b.zmax<=z: continue
        if b.zmin>217: continue
        pts,faces=s.tessellate(.025,.12)
        q=np.array([p.toTuple() for p in pts])
        for tri in q[np.asarray(faces)]:
            if tri[:,0].max()<=116 or tri[:,2].max()<=z: continue
            assert tri[:,2].max()<240
            p=[]
            for x,y in zip(tri,np.roll(tri,-1,axis=0)):
                if x[2]>=z:p.append(x)
                if min(x[2],y[2])<z<max(x[2],y[2]):
                    p.append(x+(y-x)*((z-x[2])/(y[2]-x[2])))
            if len(p)<3:continue
            geom=Polygon([(116+(x-116)*223/(240-h),y*223/(240-h)) for x,y,h in p])
            if geom.area>.0001:polygons.append(geom.buffer(0))
    return unary_union(polygons).intersection(box(147,-600,1200,600))


def check():
    from build_bench import box as block
    parts=load(ROOT/"bench.step")
    # Conservative rectangular keepout for the four optional ultrasonic
    # modules matching the original light mechanical envelopes.
    sonar=[turn(block(116,54,140,30,52,30),j) for j in range(4)]
    x0=116+223/math.tan(math.radians(64.5))
    x1=x0+33.5
    def ylimit(x):return (co*(x-116)+si*223)*960/fx
    fov=Polygon([(x0,ylimit(x0)),(x0,-ylimit(x0)),(1500,-ylimit(1500)),(1500,ylimit(1500))])
    positions=[]
    obs={}
    for cam,j in (("front",0),("rear",2)):
        orient=[turn(s,j) for s in parts]
        raw=physical(orient)
        safety=raw.union(physical(sonar))
        obs[cam]=dict(cad_intersect_ideal_fov_mm2=round(raw.intersection(fov).area,2),
                      plus_sonar_intersect_ideal_fov_mm2=round(safety.intersection(fov).area,2),
                      max_cad_shadow_x=round(raw.bounds[2],3),
                      max_sonar_shadow_x=round(safety.bounds[2],3))
        for x in (180.5,195,210,220,225,230,240,250,260,280,335,460,600,950):
            for y in (0,-80,80,-120,120,-180,180,-250,250):
                u,v=uv(x,y,17)
                disc=Point(x,y).buffer(33.5,quad_segs=64)
                def pct(obj):return round(100*disc.intersection(obj).area/disc.area,2)
                sign=1 if j==0 else -1
                positions.append([cam,sign*x,sign*y,round(u,1),round(v,1),pct(fov),pct(raw),pct(safety),pct(fov.difference(safety)),"","",""])
    with (T/"chess_sweep.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow("camera,x_forward_mm,y_left_mm,ideal_u,ideal_v,fov_area_pct,solid_shadow_pct,with_sonar_shadow_pct,usable_area_pct,measured_seen,correct_class,notes".split(","))
        w.writerows(positions)
    out=dict(assumed_size=[W,H],K=[[fx,0,960],[0,fy,540],[0,0,1]],pitch_deg=31,
             center_in_view_x_mm=x0,whole_in_view_x_mm=x1,axis_cross_17_mm=116+223/math.tan(a),
             axis_cross_ground_mm=116+240/math.tan(a),shadows=obs)
    (ROOT/"sight.json").write_text(json.dumps(out,indent=2),"utf8")
    print(out,flush=True)


def slices():
    stats={}
    for folder in (ROOT/"stl",MECH/"stl"):
        for p in folder.glob("*.stl"):
            if p.name.startswith("00"):continue
            t=trimesh.load_mesh(p)
            b=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,dtype=np.float32),
                                   tri_verts=np.asarray(t.faces,dtype=np.uint32)))
            assert b.status()==mf.Error.NoError
            dz=.2
            heights=np.arange(dz/2,t.extents[2],dz)
            sections=[b.slice(float(z)) for z in heights]
            areas=[s.area() for s in sections]
            assert min(areas)>0 and max(t.extents)<172
            stats[p.name]=dict(bounds_mm=t.extents.round(3).tolist(),sampled_layers=len(areas),
                               first_mm2=round(areas[0],2),min_mm2=round(min(areas),2),empty=0)
    (ROOT/"slices.json").write_text(json.dumps(dict(step_mm=.2,files=stats),indent=2),"utf8")
    print("Sliced",len(stats),sum(v["sampled_layers"] for v in stats.values()),flush=True)

if __name__=="__main__":
    check()
    slices()
