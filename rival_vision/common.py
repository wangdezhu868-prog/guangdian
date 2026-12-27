"""Additional sensitivity analysis with the SAME v1 cut for both encoders.
Keep the precision-first v2 operating point intact. No learning from CAD.
"""
from hashlib import sha256
import json
import shutil
from pathlib import Path
import cv2
from .infer import DEFAULT
from .evaluate import stats,save
import numpy as np

def freeze():
    root=DEFAULT.parent
    dest=root/"paired_cut"
    dest.mkdir(exist_ok=True)
    src=root/"v2"
    if (dest/"threshold.json").exists():raise FileExistsError(dest)
    for k in ("fit.json","foot.onnx"):shutil.copyfile(src/k,dest/k)
    grid=json.loads((src/"threshold.json").read_text("utf8"))
    value=json.loads((root/"v1"/"threshold.json").read_text("utf8"))["score"]
    save(dest/"threshold.json",dict(score=value,model=grid["model"],source="common cut inherited from v1, exploratory",
                own_threshold=grid["score"],grid=grid["grid"],original_selection="v1 tuned threshold on val"))
    print("locked additional threshold",value)


def report():
    root=DEFAULT.parent
    cut=json.loads((root/"paired_cut"/"threshold.json").read_text("utf8"))["score"]
    studies={}
    for label in ("test","novel","mixhold","cad"):
        if not (root/"v2"/(label+"_errors.npy")).is_file():continue
        data={name:np.load(root/name/(label+"_errors.npy"),allow_pickle=False) for name in ("v1","v2")}
        assert np.array_equal(data["v1"][:,:2],data["v2"][:,:2])
        if any(not np.any((a[:,2]>.01)&(a[:,2]<cut)) for a in data.values()):
            raise ValueError("Expected scores saved before applying the operating threshold")
        info={name:stats(rows,cut) for name,rows in data.items()}
        hit=[]
        for name,rows in data.items():
            accept=(rows[:,2]>=cut)&(rows[:,0]==1.)
            info[name]["good75"]=int((accept&(rows[:,3]<=75.)).sum())
            hit.append((accept&(rows[:,3]<=150.)).astype(float))
        d=(hit[1]-hit[0])[data["v1"][:,0]==1.]
        delta=dict(n=len(d),gained=int((d>0).sum()),lost=int((d<0).sum()),change_pp=float(100*d.mean()))
        if label=="mixhold":
            sim=np.random.default_rng(6107).choice(d,size=(8192,len(d)),replace=True).mean(1)*100
            delta["ci"]=np.percentile(sim,[2.5,97.5]).tolist()
        studies[label]=dict(arms=info,paired=delta)
        print(label,delta,info["v2"]["good"],info["v2"]["called"])
    save(root/"paired_cut"/"results.json",dict(score=cut,studies=studies))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["freeze"]:freeze()
    elif sys.argv[1:]==["report"]:report()
    else:raise ValueError("Use freeze or report")
