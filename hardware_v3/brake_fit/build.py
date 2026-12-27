"""One reversible 1:1 transfer gauge. Read the actual fixed 01/02 plates, no chassis holes."""
from pathlib import Path
import json,itertools,math,hashlib
import cadquery as cq
import trimesh
import numpy as np

ROOT=Path(__file__).resolve().parent
LIGHT=ROOT.parent/'mechanical/light/step'
Z=(0,0,1)
O=(0,0,0)
H=9.6
LEG=140.
OFFSET=24.
SHIM=.5

def block(a,b,c,d,e=0,f=H):
    return cq.Solid.makeBox(b-a,d-c,f-e,(a,c,e))

def part():
    # Local v inward from paper centreline. Pointer and face probe nominally collinear at u=0.
    polygon=[(6,-OFFSET),(86,-OFFSET),(86,-OFFSET+9),(34,-OFFSET+9),
             (23,9),(23,LEG+4),(9,LEG+4),(9,LEG+1.5),(0,LEG+1.5),
             (0,LEG-1.5),(9,LEG-1.5),(9,5),(0,.45),(0,-.45),(9,-5),
             (9,-OFFSET+9),(6,-OFFSET+9)]
    s=cq.Workplane('XY').polyline(polygon).close().extrude(H).val()
    for y in (28,68,108):
        cut=cq.Workplane("XY",origin=(16,y,-1)).slot2D(30,6,90).extrude(H+2).val()
        s=s.cut(cut)
    return s.clean()

def write_step(s,key,n):
    f=ROOT/(key+'.step')
    cq.exporters.export(s,str(f))
    z=cq.importers.importStep(str(f)).val()
    assert z.isValid() and len(z.Solids())==n and abs(z.Volume()/s.Volume()-1)<1e-5

def main():
    s=part()
    assert s.isValid() and len(s.Solids())==1
    write_step(s,'B01',1)
    path=ROOT/'B01.stl'
    cq.exporters.export(s.translate((0,OFFSET,0)),str(path),tolerance=.015,angularTolerance=.08)
    mesh=trimesh.load_mesh(path,process=True)
    assert mesh.is_volume and mesh.is_watertight and len(mesh.split())==1
    assert abs(mesh.volume/s.Volume()-1)<1e-4
    for z in np.arange(.1,H,.2):
        line=trimesh.intersections.mesh_plane(mesh,Z,(0,0,z))
        _,index,counts=np.unique(np.round(line.reshape(-1,3),6),axis=0,return_inverse=True,return_counts=True)
        assert len(line) and np.all(counts==2)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        graph=coo_matrix((np.ones(len(line)),index.reshape(-1,2).T),shape=(len(counts),)*2)
        assert connected_components(graph,directed=False,return_labels=False)==4
    panels=[cq.importers.importStep(str(LIGHT/f)).val() for f in ('01_flank_A.step','02_flank_B.step')]
    # CAD +Y is mechanically left. The drawing views bench Y=240 and Y=760 as local +260 and -260.
    assembly=panels.copy()
    checks=[]
    for sign in (1,-1):
        g=(s.mirror('XZ') if sign==1 else s).translate((147+SHIM,260*sign,0))
        rail=block(120,265,284,299,0,15)
        foil=block(147,147+SHIM,116,124,4,9)
        if sign==-1:rail,foil=rail.mirror('XZ'),foil.mirror('XZ')
        assert abs(g.distance(rail))<.0001 and abs(g.distance(foil))<.0001
        panel=panels[0 if sign==1 else 1]
        assert abs(foil.distance(panel))<.0001 and abs(g.distance(panel)-SHIM)<.0001
        assembly.extend((g,rail,foil))
        # Maximum +/-2 degrees and +/-15 mm lateral registration error. Translate in X to
        # leave .5 mm at the nearest edge of the 3 mm probe. Check against complete plate.
        for deg,dy in itertools.product((-2.,0.,2.),(-15.,0.,15.)):
            a=math.radians(deg)
            sy=sign*120-dy
            xp=147/math.cos(a)-sy*math.tan(a)+1.5*abs(math.tan(a))
            probe=g.translate((xp-147,0,0))
            pg=panel.rotate(O,Z,deg).translate((0,dy,0))
            t=(sy-147*math.sin(a))/math.cos(a)
            assert abs(t)+1.51<146.8
            gap=probe.distance(pg)
            assert abs(gap-SHIM*math.cos(a))<1.e-4
            checks.append(dict(sign=sign,yaw=deg,offset=dy,t=t,distance=gap))
    pairs=list(itertools.combinations(assembly,2))
    assert all(a.intersect(b).Volume()<1.e-6 for a,b in pairs)
    write_step(cq.Compound.makeCompound(assembly),'inspection_pose',len(assembly))
    result=dict(outer_mm=mesh.extents.tolist(),volume_mm3=s.Volume(),solid_PETG_1p27_g=s.Volume()*.00127,
                closed_slices=len(np.arange(.1,H,.2)),watertight=True,assembly_solids=len(assembly),
                zero_volume_intersections=len(pairs),shaft_mm=LEG,shim_mm=SHIM,pose_checks=checks,
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [path,ROOT/'inspection_pose.step',ROOT/'B01.step',LIGHT/'01_flank_A.step',LIGHT/'02_flank_B.step']})
    (ROOT/'inspection.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Checked',result['outer_mm'],result['solid_PETG_1p27_g'],len(checks),len(pairs))

if __name__=='__main__':main()
