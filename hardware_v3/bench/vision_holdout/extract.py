"""Tessellate the untouched assembled production STEP, with individual part IDs."""
from pathlib import Path
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from hashlib import sha256
import cadquery as cq
import numpy as np
import json
from OCP.BRepMesh import BRepMesh_IncrementalMesh

OUT=Path(__file__).resolve().parent
STEP=OUT.parents[1]/"mechanical"/"light"/"mounted.step"


def material(b):
    if b.xlen>280:return 1
    if b.xlen>225:return 2
    if b.zmin<1:return 3
    if b.zmax<56:return 0
    if b.zmin<20:return 4
    if b.zlen>100:return 5
    if b.zmin>210:return 3
    if b.xlen>100:return 6
    if b.xlen>80:return 7
    if b.zmin>=139:return 8
    return 4


def main():
    objs=[s for v in cq.importers.importStep(str(STEP)).vals() for s in v.Solids()]
    assert len(objs)==39
    xyz=[];faces=[];kind=[];parts=[];offset=0
    for i,s in enumerate(objs):
        BRepMesh_IncrementalMesh(s.wrapped,.135,False,.29,False)
        v,f=s.tessellate(.135,.29)
        v=np.array([q.toTuple() for q in v]); f=np.asarray(f,dtype=np.int32)
        # +Y from the mechanical file is left, whereas scenes.py uses right.
        v[:,1]*=-1
        f=f[:,(0,2,1)]
        k=material(s.BoundingBox())
        xyz.append(v);faces.append(f+offset);kind.extend([k]*len(f))
        parts.append(dict(num=i,material=k,faces=len(f),min=v.min(0).round(2).tolist(),max=v.max(0).round(2).tolist()))
        offset+=len(v)
    assert sum(1 for part in parts if part["material"]==0)==8
    v=np.concatenate(xyz);f=np.concatenate(faces)
    np.savez_compressed(OUT/"mesh.npz",xyz=v,faces=f,kind=np.asarray(kind,dtype=np.uint8))
    desc=dict(source="hardware_v3/mechanical/light/mounted.step",sha256=sha256(STEP.read_bytes()).hexdigest(),
              vertices=len(v),faces=len(f),solids=parts)
    (OUT/"parts.json").write_text(json.dumps(desc,indent=2),"utf8")
    print(len(objs),len(v),len(f),np.ptp(v,axis=0))
if __name__=="__main__": main()
