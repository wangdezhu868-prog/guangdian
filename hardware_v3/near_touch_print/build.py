"""Three 220x220 plates, geometry only. Reuse the verified M294 plate generator."""
from pathlib import Path
import json,sys,tempfile
from hashlib import sha256
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"tactile_fit"))
import plate
SOURCES={"D":ROOT/"near/stl","N":ROOT/"near_touch/stl","T":ROOT/"tactile/stl"}
LAYOUTS={
  "01_frame":[("N01",31,95),("N03",21,10)],
  "02_base":[("N02a",27,44),("N05a",138,38)],
  "03_sensor":[("D54",11,65),("T01",74,37),("T03a",127,37),("T04",156,38)]}
def generate():
    out={}
    for number,layout in LAYOUTS.items():
        src={}
        dest=HERE/(number+".3mf")
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            for key,x,y in layout:
                file=SOURCES[key[0]]/(key+".stl")
                raw=file.read_bytes()
                src[key]=dict(source=file.relative_to(ROOT).as_posix(),sha=sha256(raw).hexdigest())
                if key=="N03":
                    a=np.frombuffer(raw,np.dtype("3f4,(3,3)f4,u2"),offset=84).copy()
                    z=a["f1"]
                    rot=np.array([[0,1,0],[-1,0,0],[0,0,1]],np.float32)
                    z[:]=z@rot
                    z[:,:,0]-=z[:,:,0].min()
                    a["f0"][:]=a["f0"]@rot
                    raw=raw[:84]+a.tobytes()
                (path/file.name).write_bytes(raw)
            plate.OUT,plate.LAYOUT,plate.SOURCES=dest,layout,path
            rec=plate.build()
        # Read back in a strict 3MF implementation. Check every mesh and build transform.
        import lib3mf
        w=lib3mf.get_wrapper()
        m=w.CreateModel()
        r=m.QueryReader("3mf")
        r.SetStrictModeActive(True)
        r.ReadFromFile(str(dest))
        assert r.GetWarningCount()==0
        it=m.GetMeshObjects()
        count=0
        while it.MoveNext():
            q=it.GetCurrentMeshObject()
            assert q.IsValid() and q.IsManifoldAndOriented()
            assert q.GetTriangleCount()==rec["parts"][str(q.GetResourceID())]["triangles"]
            count+=1
        it=m.GetBuildItems()
        boxes=[];gaps=[]
        while it.MoveNext():
            q=it.GetCurrent()
            b=q.GetOutbox()
            p=np.array(b.MinCoordinate);t=np.array(b.MaxCoordinate)
            assert abs(p[2])<1.e-4 and min(p[:2])>=9.999 and max(t[:2])<=210.001
            for a,c in boxes:gaps.append(float(np.maximum(p[:2]-c[:2],a[:2]-t[:2]).max()))
            boxes.append((p,t))
            rec["parts"][str(q.GetObjectResourceID())]["mm"]=[p.tolist(),t.tolist()]
        assert count==len(boxes)==len(layout) and min(gaps)>7.999
        rec.update(inputs=src,strict=True,bed=[220,220],gap=min(gaps),warnings=0)
        out[number]=rec
        print(number,min(gaps),rec["solid_1p27_g"])
    (HERE/"audit.json").write_text(json.dumps(out,indent=2),"utf8")
if __name__=="__main__":generate()
