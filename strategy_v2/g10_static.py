"""Auxiliary non-recurrent control for new opponent labels, using the same ExtraTrees settings as G9."""
import os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
from pathlib import Path
from strategy_v2.g8_fit import fitting
from strategy_v2.g10_data import OUT,load,values,labels,read,digest,save,checked,source_hashes
from strategy_v2.g10_inputs import BENCH,TIMES


def train():
    path=OUT/"static.json"
    checked(not path.exists(),"Frozen static control")
    tr=load("train")
    v=tr["active"]&np.isin(TIMES,BENCH)[None]
    y=labels(tr)[v,:-3]
    spec=dict(code=digest(Path(__file__)),source=source_hashes("train"),description="G9 forest, current local vector only, no temporal state or intervention head",files={})
    for mode in ("vision","fused"):
        x=values(tr,mode=="fused")[v]
        p,err=fitting("forest",x,y)
        file=OUT/("static_"+mode+".npz")
        np.savez_compressed(file,**p)
        spec["files"][mode]=dict(n=len(y),sha256=digest(file),error=err)
    save(path,spec)
    print(spec["files"])


if __name__=="__main__":
    train()
