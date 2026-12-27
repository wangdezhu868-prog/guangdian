"""Re-use Mini light corner/post fasteners without touching the unknown Mini base."""
import hashlib,itertools,json
from pathlib import Path
import cadquery as cq
import numpy as np
import trimesh,manifold3d as mf
ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/'dummy/D54_ID4.step'
HOLES=((140.5,-8),(136.,-136.))
U,V=126.5,-103.
Z,H=140.,2.4

def box(x1,x2,y1,y2,z1,z2):
    return cq.Solid.makeBox(x2-x1,y2-y1,z2-z1,(x1,y1,z1))
def cyl(x,y,d,z1,z2):
    return cq.Solid.makeCylinder(d/2,z2-z1,(x,y,z1))
def turn(p):
    return p.rotate((0,0,0),(0,0,1),180.)
def part():
    points=[(135.5,-3),(145.5,-3),(145.5,-83),(146.5,-83),(146.5,-123),(143,-123),
            (143,-142),(129,-142),(129,-123),(106.5,-123),(106.5,-83),(135.5,-83)]
    p=cq.Workplane('XY',origin=(0,0,Z)).polyline(points).close().extrude(H).val()
    for x,y in HOLES:p=p.cut(cyl(x,y,3.5,139,144))
    return p.clean()
def step(name,parts):
    dest=ROOT/(name+'.step')
    cq.exporters.export(cq.Compound.makeCompound(parts),str(dest))
    shapes=cq.importers.importStep(str(dest)).val().Solids()
    assert len(shapes)==len(parts) and all(s.isValid() for s in shapes)
    assert abs(sum(s.Volume() for s in shapes)-sum(s.Volume() for s in parts))<.01
def overlap(a,b):
    return a.intersect(b).Volume()
def footprint(box):
    return [box.xmin,box.xmax,box.ymin,box.ymax]
def sight(objects,side,half):
    # Conservative frustum: bound union of rays to any point of a square eye box.
    # At each height z the XY extent is an exact linear interpolation. Axis aligned
    # bounding boxes for obstructions may reject valid rays but never grant visibility.
    limits=[]
    h=2400.
    for obj in objects:
        bb=obj.BoundingBox()
        if bb.zmax<=142.6+.0001:continue
        r=(bb.zmax-142.6)/(h-142.6)
        if not 0<r<1:continue
        thresh=[]
        for c,lo,hi in ((side*U,bb.xmin,bb.xmax),(side*V,bb.ymin,bb.ymax)):
            if c+half<lo:thresh.append((lo-(1-r)*(c+half))/r)
            elif c-half>hi:thresh.append(((1-r)*(c-half)-hi)/r)
            else:thresh.append(0.)
        limits.append(max(thresh))
    return min(limits)
def main():
    old=cq.importers.importStep(str(ORIGINAL)).val().Solids()
    a=part()
    sheet=box(U-20,U+20,V-20,V+20,142.4,142.6)
    printpart=a.translate((-106.5,142,-140))
    step('R01',[printpart])
    dest=ROOT/'R01.stl'
    cq.exporters.export(printpart,str(dest),tolerance=.012,angularTolerance=.08)
    mesh=trimesh.load_mesh(dest)
    assert mesh.is_watertight and mesh.is_volume and len(mesh.split())==1
    tri=mf.Manifold(mf.Mesh(vert_properties=np.asarray(mesh.vertices,np.float32),tri_verts=np.asarray(mesh.faces,np.uint32)))
    assert tri.status()==mf.Error.NoError and abs(tri.volume()/a.Volume()-1)<.0002
    areas=[tri.slice(float(z)).area() for z in np.arange(.1,H,.2)]
    assert min(areas)>0
    deck=[s for s in old if s.BoundingBox().xlen>280 and s.BoundingBox().ylen>280][0]
    hardware=[]
    for x,y in HOLES:
        bolt=cyl(x,y,6.8,142.4,145.5).fuse(cyl(x,y,3.,132.4,142.4)).clean()
        hardware.append(bolt)
        for sign in (-1,1):
            assert overlap(cyl(x*sign,y*sign,3.35,138,141),deck)<1e-5
            assert overlap(cyl(x*sign,y*sign,4.,138,141),deck)>1e-3
    additions=[a,sheet,*hardware]
    additions+=list(map(turn,additions))
    # No metal inserts modelled; nominal screw shank must stay inside the old pilot void.
    count=0
    for left,right in itertools.chain(itertools.product(additions,old),itertools.combinations(additions,2)):
        if left.BoundingBox().zmin<right.BoundingBox().zmax+1.e-5:
            assert overlap(left,right)<1.e-5,(footprint(left.BoundingBox()),footprint(right.BoundingBox()))
        count+=1
    sonar=box(54,106,-146,-116,140,170)
    reserved=[sonar,turn(sonar),box(-112,-48,-148,-84,172,300)]
    assert all(overlap(i,j)<1.e-6 for i,j in itertools.product(additions,reserved))
    gap=min(a.distance(sonar),turn(a).distance(turn(sonar)))
    step('R01_pair',additions)
    step('mounted',old+additions)
    sight_box={str(n):[sight(old+additions+reserved,sign,n/2) for sign in (1,-1)] for n in (30,34,36,40)}
    stats=dict(source_hash=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),dimensions_mm=mesh.extents.tolist(),
          single_volume_mm3=a.Volume(),pair_solid_PETG_g=2*a.Volume()*.00127,layer_count=len(areas),
          water_tight=True,added_parts=len(additions),original_solids=len(old),no_overlap_pairs=count,
          sonar_gap_mm=gap,m3_axes=4,full_width_mm=2*146.5,top_z_mm=142.6,black_mm=30.,
          id7_mechanical_xyz_mm=[U,V,142.6],id8_mechanical_xyz_mm=[-U,-V,142.6],
          baseline_mm=2*np.hypot(U,V),eye_height_mm=2400.,first_possible_occlusion_camera_offset_mm=sight_box,
          sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in ('R01.step','R01.stl','R01_pair.step','mounted.step')})
    (ROOT/'inspection.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
    print(stats)

if __name__=='__main__':main()
