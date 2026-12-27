"""Make the two-piece free-coast kit. Input STLs already in print orientation, millimetres."""
from pathlib import Path
import numpy as np
import struct,json,sys
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
HERE=Path(__file__).resolve().parent
OUT=HERE/"first.3mf"
SOURCES=HERE/"stl"
LAYOUT=[("C01",51,89),("C03",84,68)]
if (HERE.parents[1]/"tmp/pulse_3mf_check/lib3mf").is_dir():sys.path.append(str(HERE.parents[1]/"tmp/pulse_3mf_check"))
def s(x):return format(x,".9f").rstrip("0").rstrip(".") if abs(x)>.0000001 else "0"
def build():
    xml=['<?xml version="1.0" encoding="UTF-8"?>',
         '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
         '<metadata name="Title">Mini 294 free slide - C01 and C03</metadata><resources>']
    items=[];checks={};vol=0
    for i,(name,x,y) in enumerate(LAYOUT,1):
        blob=(SOURCES/(name+".stl")).read_bytes()
        n=struct.unpack_from("<I",blob,80)[0]
        assert len(blob)==84+50*n
        a=np.frombuffer(blob,np.dtype([("n","<f4",3),("xyz","<f4",(3,3)),("att","<u2")]),offset=84)["xyz"].astype(float)
        a[np.abs(a)<1.e-7]=0.
        vertices,idx=np.unique(a.reshape(-1,3),axis=0,return_inverse=True)
        triangles=idx.reshape(-1,3)
        assert np.allclose(vertices.min(0),0.)
        assert (np.diff(np.sort(triangles,axis=1),axis=1)>0).all()
        edges=np.vstack([triangles[:,[j,(j+1)%3]] for j in range(3)])
        assert len(np.unique(edges,axis=0))==3*n
        assert (np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1]==2).all()
        volume=float(np.einsum("ij,ij",a[:,0],np.cross(a[:,1],a[:,2]))/6)
        assert volume>0
        vol+=volume
        checks[str(i)]=dict(name=name,triangles=n,volume_mm3=volume,source=sha256(blob).hexdigest())
        xml.append(f'<object id="{i}" name="{name}" type="model"><mesh><vertices>')
        xml.extend('<vertex x="%s" y="%s" z="%s"/>'%tuple(map(s,v)) for v in vertices)
        xml.append('</vertices><triangles>')
        xml.extend('<triangle v1="%d" v2="%d" v3="%d"/>'%tuple(t) for t in triangles)
        xml.append('</triangles></mesh></object>')
        items.append(f'<item objectid="{i}" transform="1 0 0 0 1 0 0 0 1 {x} {y} 0"/>')
    xml.extend(['</resources><build>',*items,'</build></model>'])
    with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr('3D/3dmodel.model','\n'.join(xml))
    return dict(parts=checks,volume_mm3=vol,solid_1p27_g=vol*1.27e-3,sha=sha256(OUT.read_bytes()).hexdigest())

def check(info):
    import lib3mf
    w=lib3mf.get_wrapper()
    m=w.CreateModel()
    reader=m.QueryReader("3mf")
    reader.SetStrictModeActive(True)
    reader.ReadFromFile(str(OUT))
    assert reader.GetWarningCount()==0
    meshes=m.GetMeshObjects()
    count=0
    while meshes.MoveNext():
        obj=meshes.GetCurrentMeshObject()
        assert obj.IsValid() and obj.IsManifoldAndOriented()
        assert obj.GetTriangleCount()==info["parts"][str(obj.GetResourceID())]["triangles"]
        count+=1
    it=m.GetBuildItems()
    bounds=[];gaps=[]
    while it.MoveNext():
        obj=it.GetCurrent()
        box=obj.GetOutbox()
        p=np.array(box.MinCoordinate);q=np.array(box.MaxCoordinate)
        assert abs(p[2])<.0001 and min(p[:2])>=9.999 and max(q[:2])<=210.001
        for a,b in bounds:gaps.append(float(np.maximum(p[:2]-b[:2],a[:2]-q[:2]).max()))
        bounds.append((p,q))
        info["parts"][str(obj.GetObjectResourceID())]["bounds_mm"]=[p.tolist(),q.tolist()]
    assert count==len(bounds)==2 and min(gaps)>7.999
    info.update(lib3mf_strict=True,warnings=0,bed_mm=[220,220],min_xy_gap_mm=min(gaps))
    (HERE/"first.json").write_text(json.dumps(info,indent=2),"utf8")
    print(count,info["solid_1p27_g"],min(gaps),info["sha"])
if __name__=="__main__":check(build())
