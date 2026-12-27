"""One generic 220 mm bed, strict lib3mf reread. No machine-specific G-code."""
import hashlib,importlib.util,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
ROOT=Path(__file__).resolve().parent

def pack():
    sys.path.append(str(ROOT.parents[1]/'tmp/pulse_3mf_check'))
    import lib3mf
    spec=importlib.util.spec_from_file_location('brake_3mf',ROOT.parent/'tactile_fit/plate.py')
    plate=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plate)
    dest=ROOT/'B01.3mf'
    plate.HERE=plate.SOURCES=ROOT
    plate.OUT=dest
    plate.LAYOUT=[('B01',67,26)]
    info=plate.build()
    with ZipFile(dest) as z:contents={k:z.read(k) for k in z.namelist()}
    name='3D/3dmodel.model'
    contents[name]=contents[name].replace(b'Mini 294 front A sensor fixture',b'Mini M294 reversible transfer gauge')
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for k,v in contents.items():z.writestr(k,v)
    w=lib3mf.get_wrapper()
    m=w.CreateModel()
    r=m.QueryReader('3mf')
    r.SetStrictModeActive(True)
    r.ReadFromFile(str(dest))
    assert r.GetWarningCount()==0
    meshes=m.GetMeshObjects()
    assert meshes.MoveNext()
    obj=meshes.GetCurrentMeshObject()
    assert obj.IsValid() and obj.IsManifoldAndOriented()
    assert obj.GetTriangleCount()==info['parts']['1']['triangles'] and not meshes.MoveNext()
    it=m.GetBuildItems()
    assert it.MoveNext()
    b=it.GetCurrent().GetOutbox()
    box=np.stack([b.MinCoordinate,b.MaxCoordinate])
    assert np.allclose(box,[[67,26,0],[153,194,9.6]]) and not it.MoveNext()
    info.update(sha=hashlib.sha256(dest.read_bytes()).hexdigest(),bed_mm=[220,220],bounds_mm=box.tolist(),
                lib3mf_strict=True,warnings=0)
    (ROOT/'plate.json').write_text(json.dumps(info,indent=2)+'\n','utf8')
    print(info)

if __name__=='__main__':pack()
