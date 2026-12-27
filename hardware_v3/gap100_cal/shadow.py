"""Sample actual Q31 STEP occlusion at the 17 mm plane, before raster clipping."""
from pathlib import Path
import json
from hashlib import sha256
from shapely.geometry import box,mapping
from hardware_v3.gap100.coverage import HW,read,tess,mesh_of,envelopes,rot,turn,shadows,np,CENTRES
ROOT=Path(__file__).parent


def build():
    step=HW/"mechanical/quad/mounted.step"
    shapes=read(step)+list(envelopes().values())
    geo=[mesh_of(s) for s in shapes]
    out=dict(mesh=sha256(step.read_bytes()).hexdigest(),height=17,strip=[147,-350,390,350],views={})
    for i,key in enumerate(("F31","L31","B31","R31")):
        cam=CENTRES[key]
        p=(*turn(*cam[:2],i),cam[2])
        skip=[j for j,s in enumerate(shapes) if s.isInside(p)]
        assert len(skip)==1
        triangles=rot(np.concatenate([g for j,g in enumerate(geo) if j not in skip]),i)
        mask=shadows(triangles,cam,17.).intersection(box(*out["strip"]))
        out["views"][key]=dict(spot=p,skip=skip[0],max_x_mm=mask.bounds[2] if not mask.is_empty else None,
                           mask=mapping(mask.simplify(.0001)))
        print(key,mask.bounds,flush=True)
    (ROOT/"shadow.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False),encoding="utf8")


if __name__=="__main__":build()
