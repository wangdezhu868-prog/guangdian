"""Read manufactured geometry back from disk and test mating bolt axes."""
from pathlib import Path
import csv,json
import cadquery as cq
import trimesh
import ezdxf
from make_kit import ROOT,rot,cyl,X


def read(path):
    return [s for obj in cq.importers.importStep(str(path)).vals() for s in obj.Solids()]


def check(folder):
    details=json.loads((folder/"inspection.json").read_text("utf8"))
    cfg=details["config"]
    H=cfg["outer_mm"]/2
    z=cfg["deck_z_mm"]
    with (folder/"cut"/"interfaces.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    dxf=ezdxf.readfile(folder/"cut"/"deck_cut_mm.dxf")
    assert dxf.units==ezdxf.units.MM
    circles=sorted((round(h.dxf.center[0],4),round(h.dxf.center[1],4),round(h.dxf.radius*2,4))
                   for h in dxf.modelspace().query("CIRCLE"))
    planned=sorted(tuple(round(float(h[k]),4) for k in ("x_mm","y_mm","diameter_mm"))
                   for h in rows if h["cut"]=="True")
    assert circles==planned
    assert len(dxf.modelspace().query("LWPOLYLINE"))==1+details["window_count"]
    objects=read(folder/"mounted.step")
    assert all(v.isValid() for v in objects)
    aux=[]
    if cfg.get("four_cameras"):
        aux=read(ROOT.parent/"electronics"/"parts"/"aux_pi_placed.step")
        assert len(aux)==1
        assert all(s.intersect(aux[0]).Volume()<1.e-5 for s in objects
                   if not (109.99<s.BoundingBox().xlen<110.01 and s.BoundingBox().ymax<37))
    bounds=[(s,s.BoundingBox()) for s in objects+aux]
    tested=[]
    def probe(key,shaft):
        bb=shaft.BoundingBox()
        for item,t in bounds:
            # This placeholder intentionally encloses its real adapter plate.
            if key=="aux_pi" and 109.99<t.xlen<110.01 and t.ymax<37:
                continue
            if all(min(getattr(bb,c+"max"),getattr(t,c+"max"))-max(getattr(bb,c+"min"),getattr(t,c+"min"))>.0001 for c in 'xyz'):
                assert item.intersect(shaft).Volume()<1e-5,(key,item.Center())
        tested.append(key)
    for k in range(4):
        for y,levels in ((8,(24,39)),(-8,(24,39)),(H-11,(24,38)),(11-H,(31,45))):
            for level in levels:
                probe("skirt",rot(cyl(3.15,(H-23,y,level),24,X),k))
    for row in rows:
        key=row["interface"]
        x,y=[float(row[f"{k}_mm"]) for k in "xy"]
        if key in ("corner","middle"):
            probe(key,cyl(3.15,(x,y,z-7),12))
        if key in ("camera","side_camera"):
            probe(key,cyl(3.15,(x,y,z-4),11))
        if key=="aux_pi":
            probe(key,cyl(3.15,(x,y,z-4),16))
    for name,v in details["parts"].items():
        m=trimesh.load_mesh(folder/"stl"/(name+".stl"))
        assert m.is_watertight and m.is_volume and len(m.split(only_watertight=False))==1
        assert abs(m.bounds[0]).max()<.01
    result=dict(solids=len(objects),plate_holes=len(circles),step_bolt_axes={k:tested.count(k) for k in sorted(set(tested))},
                aux_plate_checked=bool(aux),stl_skus=len(details["parts"]))
    (folder/"fit_check.json").write_text(json.dumps(result,indent=2),"utf8")
    print(folder.name,result,flush=True)


if __name__=="__main__":
    for variant in ("light","quad","kit"):
        check(ROOT/variant)
