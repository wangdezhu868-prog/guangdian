"""Stress camera observations, never pass the label, piece ID or future position to a policy.
Calibrate only the team/value confusion channel, not real-camera performance.
"""
from pathlib import Path
import json,hashlib
import numpy as np

V={"pawn":1,"advisor":2,"elephant":2,"horse":3,"cannon":3,"rook":5,"king":10}
ROOT=Path(__file__).resolve().parents[1]/"rival_vision"/"results"/"glyph2"
def code(label):
    if not label:return 22
    team,piece=label.split("_")
    return 11*({"red":0,"white":1}.get(team,2))+V.get(piece,0)
def table():
    audit=json.loads((ROOT/"audit.json").read_text("utf8"))
    hist=np.zeros((33,33),np.int64)
    for key,meta in audit["sources"].items():
        raw=(ROOT/(key+"_rows.json")).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==meta["sha256"]
        for frame in json.loads(raw):
            for r in frame["plus"]["rows"]:hist[code(r["label"]),code(r["pred"])]+=1
    assert hist.sum()==audit["all"]["plus"]["n"]==3045
    return hist
def cdf(counts):
    # Inputs already marked missing/unknown by the simulator stay missing/unknown.
    counts=counts.copy()
    zero=np.flatnonzero(counts.sum(1)==0)
    counts[zero,zero]=1
    return np.cumsum(counts,1)/counts.sum(1,keepdims=True)
def noisy(torch,raw,lut,u):
    out=raw.clone()
    valid=(raw[...,0]>=0)&(raw[...,2]>=0)&(raw[...,3]>0)
    ids=(raw[...,2].long()*11+raw[...,3].long()).clamp(0,32)
    k=(lut[ids]<u[...,None]).sum(-1).clamp(max=32)
    out[...,2]=torch.where(valid,torch.where(k>=22,-1,k//11).float(),raw[...,2])
    out[...,3]=torch.where(valid,(k%11).float(),raw[...,3])
    return out
