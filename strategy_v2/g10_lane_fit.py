"""Post-hoc challenge to the observed-side baseline. Train-only estimates, no GRU retraining."""
import numpy as np
from strategy_v2.g10_data import OUT,ROOT,load,read,digest,checked,save,source_hashes,SEEDS,RECORD,labels
from strategy_v2.g10_inputs import TIMES,BENCH,SIZES
from strategy_v2.g10_lane import lane
from strategy_v2.g10_forest import fit


def prep(split,d):
    groups=[]
    for tag in SEEDS:
        if not tag.startswith(split):
            continue
        with np.load(ROOT/"results"/"g9"/(tag+".npz")) as z:
            groups.append(z["tracks"][0])
    tr=np.concatenate(groups)
    features=[]
    for t in BENCH:
        i=TIMES.index(t)
        features.append(lane(d["x"][:,i-4:i+1],tr[:,t-RECORD],d["side"]))
    return np.stack(features,1)


if __name__=="__main__":
    path=OUT/"lane.json"
    checked(not path.exists(),"Frozen lane")
    tr=load("train")
    x=prep("train",tr)
    ids=[TIMES.index(t) for t in BENCH]
    k=tr["active"][:,ids]
    event=tr["event"][:,ids]
    y=np.eye(SIZES[1])[event]
    selected=(event==1)|(event==2)
    report=dict(source=source_hashes("train"),code={f:digest(ROOT/f) for f in ("g10_lane.py","g10_lane_fit.py","g10_forest.py")},
       scope="Post-hoc after the main G10 report. Specialised enemy-side and event heads using camera-only geometry. Compare CV 0.3 and 0.6s.",
       prior=digest(OUT/"report.json"),models={})
    for prefix,ok in (("",k),("standard_only_",k&(tr["domain"]==0)[:,None]),("random_only_",k&(tr["domain"]==1)[:,None])):
        for key,mask,target in (("lane",ok&selected,y[:,:,1:3]),("event",ok,y)):
            m=fit(x[mask],target[mask])
            name=prefix+key
            file=OUT/(name+".npz")
            np.savez_compressed(file,**m)
            report["models"][name]=dict(n=int(mask.sum()),sha256=digest(file))
            print(name,int(mask.sum()),flush=True)
    save(path,report)
