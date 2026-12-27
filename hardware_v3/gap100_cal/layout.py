"""The Q31 two-leaf board uses the same camera-facing coordinate convention on all faces."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,math,csv
import numpy as np
from hardware_v3.gap100.matrix import turn,position,NAMES,SIDES

ROOT=Path(__file__).resolve().parent
DISK_RADIUS=33.5
BLACK=15.
DOT=1.
TILE_N=(219,341)
TILE_Y=(-272,272)
SETS=("FB","LR")
CHECK_PER_LEAF=9


def family(cam):return SETS[NAMES.index(cam)%2]


def dots(kind):
    first=(226.,239.,254.) if kind=="FB" else (246.75,259.,270.)
    # Physical nodes in mm, from the centre of the car. Positive tangent is left.
    reserve=233.75 if kind=="FB" else 256.75
    grid=[(first[0],(14,84,150,222)),(reserve,(14,84,142,183,216,246 if kind=="FB" else 230)),
          (first[1],(45,116,165,252)),
          (first[2],(15,85,147,223,266)),(288.,(15,89,149,222,268)),
          (315.,(14,115,165,245)),(337.,(18,92,145,220,268))]
    points=[]
    for sign in (1,-1):
        for n,vs in grid:
            points.extend((n,sign*v) for v in vs)
    return np.asarray(points,float)


def checks(kind):
    points=[]
    for sign in (1,-1):
        g=99. if sign==1 else 100.
        for s in ("P72","P120","P147","AP15","AP30","AP45"):
            r=position("F",s,g)
            points.append((r["normal_mm"],sign*r["tangent_left_mm"]))
        points.extend([(273.,sign*8),(304.,sign*133),
                       (233. if kind=="FB" else 253.,sign*130.)])
    return np.array(points,float)


def anchors(kind):
    start=41 if kind=="FB" else 51
    return {start+j:xy for j,xy in enumerate((x,s*y) for s in (1,-1)
                                         for x in (280.,331.) for y in (51.,198.))}


def corners(pt):
    return np.asarray(pt)+BLACK/2*np.array([[-1.,1.],[1.,1.],[1.,-1.],[-1.,-1.]])


def page_xy(n,v):
    return float(n)-202.,float(v)+(14. if v>0 else 283.)


def records(kind):
    for role,items in (("anchor",anchors(kind).items()),("fit",enumerate(dots(kind))),
                       ("check",enumerate(checks(kind)))):
        for j,(u,v) in items:
            a,b=page_xy(u,v)
            yield dict(board=kind,leaf="A" if v>0 else "B",role=role,id=j,n_mm=float(u),
                       left_mm=float(v),top_z_mm=17.,paper_from_left_mm=a,paper_from_bottom_mm=b)


def triangles(kind):
    return np.array(json.loads((ROOT/"cells.json").read_text(encoding="utf8"))[kind],dtype=np.int32)


def verify(kind):
    items=list(records(kind))
    assert len(checks(kind))==CHECK_PER_LEAF*2 and len(anchors(kind))==8
    for j,o in enumerate(items):
        x,y=o["n_mm"],o["left_mm"]
        assert 10<=o["paper_from_left_mm"]<=200 and 10<=o["paper_from_bottom_mm"]<=287
        for q in items[j+1:]:
            dx,dy=abs(q["n_mm"]-x),abs(q["left_mm"]-y)
            if q["role"]=="anchor" or o["role"]=="anchor":
                assert max(dx,dy)>12.,(o,q)
            else:assert math.hypot(dx,dy)>5.5,(o,q)


def build():
    from scipy.spatial import Delaunay
    out={}
    all_rows=[]
    for kind in SETS:
        verify(kind)
        p=dots(kind)
        tri=Delaunay(p)
        vertices=p[tri.simplices]
        twice_area=abs(np.linalg.det(vertices[:,1:]-vertices[:,:1]))
        longest=np.linalg.norm(np.diff(vertices[:,[0,1,2,0]],axis=1),axis=2).max(axis=1)
        assert min(twice_area/longest)>3.,kind
        out[kind]=tri.simplices.tolist()
        all_rows.extend(records(kind))
    (ROOT/"cells.json").write_text(json.dumps(out,separators=(",",":"))+"\n",encoding="utf8")
    with (ROOT/"targets.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader();w.writerows(all_rows)
    print(len(all_rows),{k:len(v) for k,v in out.items()})


if __name__=="__main__":build()
