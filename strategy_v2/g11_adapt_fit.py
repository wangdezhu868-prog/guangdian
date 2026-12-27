"""Post-hoc physic-domain specialists; no future G11 trajectories are loaded."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,digest,save,read,checked
from strategy_v2.g11_policy import Sensors,RISK,pick
from strategy_v2.g11_data import train,batches
from strategy_v2.g11_adapt import motion
from strategy_v2.g8_fit import fitting


def fit():
    path=OUT/"adapt_models.json"
    checked(not path.exists(),"Frozen exploratory models")
    data=dict(prior=digest(OUT/"report.json"),training=digest(OUT/"fit.json"),
            code={f:digest(ROOT/f) for f in ("g11_adapt.py","g11_adapt_fit.py")},
            note="Retrospective after primary G11 results. Only G9 examples used to fit. Fixed 0.08 threshold, same features, same OOF target. No domain labels at inference.",
            models={})
    d=train()
    k=d["keep"]
    v=d["win"]-RISK*d["risk"]
    base=v[:,:2].mean(1)
    a,b=batches(d,Sensors(),"fused")
    with np.load(OUT/"oof.npz") as p:
        checked((p["board"]==d["board"]).all(),"OOF order changed")
        switch=pick(p["fused"],b[1],b[2])
    def export(name,xx,yy):
        # A paired negative target retains 2-D export independent of sklearn squeeze rules.
        p,e=fitting("forest",xx,np.stack((yy,1.-yy),1))
        f=OUT/(name+".npz")
        np.savez_compressed(f,**p)
        data["models"][name]=dict(n=len(yy),sha256=digest(f),error=e)
    for j,t in enumerate((20,24)):
        info=(a,b)[j]
        y=v[:,2+j]-base
        if j==0:
            y-=np.where(switch,v[:,3]-base,0.)
        export("tag_"+str(t),motion(d["hist"][k,j]),d["domain"][k].astype(float))
        for num,key in enumerate(("std_","dr_")):
            z=k&info[1]&~info[2]&(d["domain"]==num)
            export(key+str(t),info[0][z],y[z])
    save(path,data)
    print("Fitted G9 only, secondary",len(data["models"]))


if __name__=="__main__":
    fit()
