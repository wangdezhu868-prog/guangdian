"""Passive through-window support, no additional holes in the light deck."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from build import *
import ezdxf
DROP=7 if "--low" in sys.argv else 0
if DROP:
    OUT=OUT/"low"
    OUT.mkdir(exist_ok=True)
def stl(key,obj,flip):
    assert obj.isValid() and len(obj.Solids())==1
    out=OUT/"step"/(key+".step")
    obj.exportStep(str(out))
    parts=read(out)
    assert len(parts)==1 and abs(parts[0].Volume()-obj.Volume())<.01
    s=parts[0].rotate((0,0,0),(0,1,0),90) if flip else parts[0]
    b=s.BoundingBox()
    path=OUT/"stl"/(key+".stl")
    s.translate((-b.xmin,-b.ymin,-b.zmin)).exportStl(str(path),tolerance=.015,
                angularTolerance=.09,relative=False,parallel=False)
    t=trimesh.load_mesh(path)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent
    assert abs(t.volume-obj.Volume())/obj.Volume()<.001 and len(t.split(only_watertight=False))==1
    assert max(t.extents)<180 and np.max(np.abs(t.bounds[0]))<.001
    shape=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert shape.status()==mf.Error.NoError
    area=[shape.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(area)>0
    return dict(STL_mm=np.round(t.extents,3).tolist(),PETG_g=round(obj.Volume()*PETG,3),
                wt=True,connected=True,slices_at_0_2_mm=len(area),minimum_mm2=round(min(area),3))




def shadow(solids,height):
    angles=np.arange(0,360,.25)
    mask=np.zeros(len(angles),bool)
    for s in solids:
        x,y,(low,hi)=bbox(s)
        if not low<=height<=hi:continue
        p,f=tess(s)
        for tri in p[f]:
            pts=[]
            for a,b in zip(tri,np.roll(tri,-1,axis=0)):
                if min(a[2],b[2])<=height<max(a[2],b[2]):
                    q=a+(b-a)*(height-a[2])/(b[2]-a[2])
                    pts.append(math.degrees(math.atan2(q[1]+6,q[0])))
            if len(pts)==2:
                first=pts[0]
                arc=(pts[1]-first+180)%360-180
                dist=(angles-first+180)%360-180
                mask|=(dist>=min(arc,0))&(dist<=max(arc,0))
    runs=[]
    for i in np.where(mask & ~np.roll(mask,1))[0]:
        j=int(i)
        while mask[j%len(mask)]:j+=1
        runs.append([float(angles[i]),float(angles[(j-1)%len(mask)])])
    return dict(z=height,occluded_deg=float(mask.sum()*.25),sampled_ranges_deg=runs)

def run():
    for a in ("stl","step"):(OUT/a).mkdir(exist_ok=True)
    raw=read(HERE/"installed.step")
    assert len(raw)==233
    old={f"old_{i}":v for i,v in enumerate(raw)}
    # Replace the four original 5mm MCU standoffs; do not overlap new feet.
    removed=[]
    for k,v in list(old.items()):
        b=v.BoundingBox()
        if abs(b.zmin-140)<.01 and abs(b.zmax-145)<.01 and abs(abs(v.Center().x)-38)<.01:
            removed.append(k); del old[k]
    assert len(removed)==4
    base=box(16,55,-5,5,140,145).fuse(box(45,55,-5,5,145,198-DROP)).cut(
         cyl(22,0,139,3.5,8),cq.Solid.makeCone(1.75,3.75,2,(22,0,143.5),Z),
         cyl(38,0,139,2.5,8),cyl(50,0,187-DROP,2.5,12)).clean()
    foot=box(16,43,-5,5,134.5,138.5).fuse(box(16,31.6,-5,5,138.5,139.8)).cut(cyl(22,0,133,3.5,8)).clean()
    out={"T07":stl("T07",base,False),"T09":stl("T09",foot,False)}
    top=box(-55,55,-49,37,198,200)
    new={"radar":box(-42.5,42.5,-48.5,36.5,200,255)}
    d=ezdxf.new("R2010");d.units=4
    dwg=d.modelspace()
    dwg.add_lwpolyline([(-55,-49),(55,-49),(55,37),(-55,37)],close=True)
    for xx in (-1,1):
        for y in (-30,18):
            m=f"_{xx}_{y}"
            def put(s):return (s if xx==1 else s.mirror("YZ")).translate((0,y,0))
            new["post"+m]=put(base)
            new["clamp"+m]=put(foot)
            new["bolt"+m]=put(cyl(22,0,130.75,3,12.5).fuse(cq.Solid.makeCone(1.5,3,1.5,(22,0,143.25),Z)))
            new["nut"+m]=put(cyl(22,0,132,6.4,2.5).cut(cyl(22,0,131,3.1,4)))
            new["topbolt"+m]=put(cyl(50,0,190,2.45,8).fuse(cyl(50,0,198,3,2),cyl(50,0,200,6,3)).clean())
            new["pcbolt"+m]=put(cyl(38,0,140.5,2.45,4.5).fuse(cyl(38,0,145,3,1.5),cyl(38,0,146.5,6,3)).clean())
            top=top.cut(cyl(xx*50,y,197,3.5,5))
            dwg.add_circle((xx*50,y),1.75)
    d.saveas(OUT/"T08.dxf")
    top=top.translate((0,0,-DROP))
    for k in list(new):
        if k.startswith(("topbolt","radar")):new[k]=new[k].translate((0,0,-DROP))
    top.exportStep(str(OUT/"step"/"T08.step"))
    new["top"]=top
    route={f"wire{i}":s for i,s in enumerate(read(HERE/"routing.step"))}
    # Example 16 x 10 lateral cable channel for USB and vertical exit past lid.
    cable={"usb":box(32.5,67,-14,2,151,161),"riser":box(58,67,-14,2,161,212)}
    checks=check({**old,**route,**new,**cable},only=set(new)|set(cable))
    new.update(cable)
    path=OUT/"overlay.step"
    cq.Compound.makeCompound(list(new.values())).exportStep(str(path))
    assert len(read(path))==len(new)
    out.update(removed=removed,checks=checks,brackets_g=round(4*(base.Volume()+foot.Volume())*PETG,3),
      scans=[shadow(list(old.values())+[s for k,s in new.items() if k!="radar"],z) for z in (230,237,245)],
      g10_g=round(top.Volume()*.00185,3),center=[0,-6,200-DROP],radar_top=255-DROP)
    (OUT/"fit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
if __name__=="__main__":run()
