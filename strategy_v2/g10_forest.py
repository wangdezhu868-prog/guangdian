"""Secondary specialized temporal regressors, selected after GRU validation but before test scoring."""
import os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from pathlib import Path
from strategy_v2.g8_live import predict
from strategy_v2.g10_inputs import TIMES,BINARY,BENCH
from strategy_v2.g10_data import OUT,ROOT,checked,load,source_hashes,save,digest,values
from strategy_v2.g10_window import windows


def fit(x,y):
    est=ExtraTreesRegressor(n_estimators=96,max_depth=9,max_features=.45,min_samples_leaf=5,
                          random_state=7121,n_jobs=2).fit(x,y)
    trees=[t.tree_ for t in est.estimators_]
    size=max(t.node_count for t in trees)
    def pack(name,dtype):
        result=np.zeros((len(trees),size),dtype)
        for i,t in enumerate(trees):
            result[i,:t.node_count]=getattr(t,name)
        return result
    val=np.zeros((len(trees),size,y.shape[1]),np.float32)
    for i,t in enumerate(trees):
        val[i,:t.node_count]=t.value[:,:,0]
    z=dict(kind=np.array("forest"),feature=pack("feature",np.int32),left=pack("children_left",np.int32),
        right=pack("children_right",np.int32),threshold=pack("threshold",np.float64),depth=np.array(9),
        columns=np.array(x.shape[1]),value=val)
    ref=est.predict(x[:512])
    checked(abs(ref-predict(x[:512],z)).max()<2.e-6,"Parity")
    return z


def threshold(y,p):
    options=[]
    for cut in np.arange(.01,.96,.01).round(2):
        hits=p>=cut
        tp=(hits&y).sum()
        options.append((float(2*tp/max(1,y.sum()+hits.sum())),float(cut)))
    return max(options)


def main():
    path=OUT/"window.json"
    checked(not path.exists(),"Frozen windows")
    tr=load("train")
    k=tr["active"][:,4:]
    val=tr["board"]%4==0
    target=tr["binary"][:,4:,:6]
    valid=k&val[:,None]&np.isin(TIMES[4:],BENCH)[None]
    rec=dict(code={s:digest(ROOT/s) for s in ("g10_forest.py","g10_window.py","g10_data.py","g10_inputs.py")},
             sources=source_hashes("train"),note="ExtraTrees, five local frames. Secondary after GRU development. First six contact labels only.",
             n=int(k.sum()),fit={},limits={},scores={})
    for mode in ("fused","vision"):
        x=windows(values(tr,mode=="fused"))
        a=k&~val[:,None]
        p=fit(x[a],target[a])
        q=predict(x[valid],p)
        cuts=rec["limits"][mode]={}
        scores=rec["scores"][mode]={}
        for j,name in enumerate(BINARY[:6]):
            scores[name],cuts[name]=threshold(target[valid][:,j],q[:,j])
        print(mode,scores,flush=True)
        for prefix,allowed in [("",k),("standard_only_",k&(tr["domain"]==0)[:,None]),
                              ("random_only_",k&(tr["domain"]==1)[:,None])]:
            p=fit(x[allowed],target[allowed])
            key=prefix+"window_"+mode
            file=OUT/(key+".npz")
            np.savez_compressed(file,**p)
            rec["fit"][key]=digest(file)
    save(path,rec)


if __name__=="__main__":
    main()
