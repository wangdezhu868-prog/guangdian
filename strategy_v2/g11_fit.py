"""Preregistered G11 tree policy from G9 only. Does not open any G11 match file."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
from pathlib import Path
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,read,digest,save,checked,source_hashes,design
from strategy_v2.g11_policy import Sensors,MODES,GATE,RISK,pick,predict
from strategy_v2.g11_data import train,batches
from strategy_v2.g8_fit import fitting


def spec():
    files=("g11_data.py","g11_policy.py","g11_fit.py","g8_fit.py","g7_fit.py")
    weights=("window_fused.npz","window_vision.npz","lane.npz","event.npz","window.json")
    return dict(data=design(),archive=[source_hashes(z) for z in ("train","test")],
        source={f:digest(ROOT/f) for f in files},g10={f:digest(OUT.parent/"g10"/f) for f in weights},
        g8=digest(OUT.parent/"g8"/"gate.npz"),threshold=GATE,risk_weight=RISK,
        note="G9 all 1920 used to fit G11. G10 had prior access to the G9 development set. OOF continuation is a target builder, not an independent score. No G11 test inputs or labels opened.")


def fit():
    path=OUT/"fit.json"
    checked(not path.exists(),"G11 locked")
    save(OUT/"training.json",spec())
    d=train()
    rec=dict(plan=digest(OUT/"training.json"),n=int(d["keep"].sum()),boards=np.unique(d["board"]).tolist(),models={})
    value=d["win"]-RISK*d["risk"]
    base=value[:,:2].mean(1)
    early=value[:,2]-base
    late=value[:,3]-base
    sensors=Sensors()
    rows={}
    for mode in MODES:
        a,b=batches(d,sensors,mode)
        valid=d["keep"]
        trained=valid&b[1]&~b[2]
        q=np.zeros(len(valid))
        for fold in range(4):
            val=d["board"]%4==fold
            k=trained&~val
            checked(set(d["board"][k]).isdisjoint(d["board"][val]),"OOF overlap")
            p,_=fitting("forest",b[0][k],late[k,None])
            q[val]=predict(b[0][val],p)[:,0]
        deferred=pick(q,b[1],b[2])
        advantage=early-np.where(deferred,late,0.)
        rows[mode]=q
        for t,z,y in ((20,a,advantage),(24,b,late)):
            tr=valid&z[1]&~z[2]
            p,e=fitting("forest",z[0][tr],y[tr,None])
            name=mode+"_"+str(t)
            dest=OUT/(name+".npz")
            np.savez_compressed(dest,**p)
            rec["models"][name]=dict(sha256=digest(dest),train=int(tr.sum()),error=e,late_oof=int(deferred.sum()),
                                      mean_target=float(y[tr].mean()))
        print(mode,rec["models"][mode+"_20"],flush=True)
    np.savez_compressed(OUT/"oof.npz",board=d["board"],**rows)
    rec["oof"]=digest(OUT/"oof.npz")
    save(path,rec)


if __name__=="__main__":
    fit()
