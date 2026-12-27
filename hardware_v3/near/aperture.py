"""Independent full-image frustum test, including rays above the horizon."""
from optics import *

def project_surface(tri,cam):
    x0,y0,h,t=cam
    angle=math.radians(t)
    ss,cc=math.sin(angle),math.cos(angle)
    q=tri.astype(np.float64)
    x,y,dh=q[:,:,0]-x0,q[:,:,1]-y0,h-q[:,:,2]
    w=x*cc+dh*ss
    u=W/2*w-FX*y
    v=H/2*w+FY*(dh*cc-x*ss)
    p=np.stack((u,v,w),-1)
    d=np.stack((w-.01,u,v,W*w-u,H*w-v),-1)
    valid=(d.max(axis=1)>=0).all(axis=-1)
    solids=[]
    for points,distances in zip(p[valid],d[valid]):
        xy=points[:,:2]/points[:,2:] if distances.min()>=0 else clip(points,distances)
        if len(xy)<3:continue
        a=Polygon(xy)
        if a.area>1.e-6:solids.append(a.buffer(0))
    return union_all(solids,grid_size=.0001)

def info(obj):
    return dict(area_px2=round(obj.area,3),percentage=round(100*obj.area/(W*H),4),
                extent=None if obj.is_empty else [round(v,2) for v in obj.bounds])

def main():
    with np.load(ROOT/"sight_mesh.npz") as zz:parts={k:zz[k] for k in zz}
    results={}
    for label,(variant,key) in TESTS.items():
        ordinary,sonar=select(parts,variant,key)
        solid=project_surface(ordinary,ANG[key])
        mask=solid.union(project_surface(sonar,ANG[key]))
        out=dict(mounted=info(solid),including_sonar=info(mask))
        for y in [0,-80,80,-120,120,-147,147]:
            p=Point(*ray(180.5,y,17,ANG[key]))
            if label=="D54":assert rect(0,0,W,H).covers(p) and not mask.covers(p)
        if label=="D54_main":assert mask.area<.01
        if label=="N45":assert not mask.covers(Point(*ray(180.5,0,17,ANG[key])))
        results[label]=out
        print(label,out,flush=True)
    (ROOT/"aperture.json").write_text(json.dumps(results,indent=2),"utf8")
if __name__=="__main__":main()
