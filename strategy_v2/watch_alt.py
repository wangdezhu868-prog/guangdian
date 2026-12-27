"""NumPy-only 102 s observer for Mini. No simulator imports or controller calls."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

DEFAULT=Path(__file__).resolve().parent/"results"/"watch"/"alt"
MARGINS=tuple(round(i*.05,2) for i in range(13))


def features(x):
    """A prefix only. No score labels, role, side, stage, terminal or rival command."""
    if x.ndim!=3 or x.shape[2]!=58 or x.shape[1]<41 or x.shape[1]>171:
        raise ValueError("expected [N, 41..171, 58]")
    if x.dtype!=np.float32 or not np.isfinite(x).all(): raise ValueError("finite float32 required")
    h=x[:,:,[0,1,2,3,6,9,10,11,12,13,16,17,18,19,21,22,23,32,33,34,35,36,37,38,40,41]]
    columns=[x[:,-1]]
    for window in (10,40,len(x[0])):
        period=h[:,-window:]
        # Explicit float64 reductions avoid precision drift between scalar/batch.
        columns.extend([period.mean(1,dtype=float),period.std(1,dtype=float),
                        period[:,:,6:14].min(1),period[:,:,6:14].max(1)])
    # Recent and maximal locally observed score evidence near either goal.
    for region in (x[:,:,0]<.32,x[:,:,0]>.68):
        last=np.maximum(0,(region*np.arange(x.shape[1])).max(1))
        values=x[:,:,[10,11,12,13,16,17,18]]
        columns += [region.mean(1)[:,None],(last/x.shape[1])[:,None],
                    values[np.arange(len(x)),last]*region.any(1)[:,None],
                    (values*region[...,None]).max(1)]
    return np.ascontiguousarray(np.concatenate(columns,1),dtype=np.float64)


def gate(x,stage):
    """Original eligibility. Its phase is a guard only and never a classifier input."""
    stage=np.asarray(stage)
    if stage.shape!=(len(x),): raise ValueError("one phase per history")
    z=x[:,-1]
    return (stage==8)&(z[:,6]>.5)&((z[:,12]-z[:,13])<np.float32(-.14))


def margin(hist,linear):
    return np.minimum(hist[:,0]-hist[:,2],linear[:,0]-linear[:,2])


def decide(hist,linear,eligible,cut):
    if cut not in MARGINS: raise ValueError("bad frozen margin")
    return (np.asarray(eligible,bool)&(margin(hist,linear)>cut)).astype(np.int64)


def softmax(q):
    e=np.exp(q-q.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True)


def predict_arrays(f,weights):
    """Evaluate numeric-only HistGradientBoosting trees and regularized softmax."""
    w=weights
    features_idx,thresholds,left,right,leaves=[w[k] for k in ("feature","threshold","left","right","leaf")]
    trees=np.arange(len(leaves))[None,:]
    index=np.zeros((len(f),len(leaves)),dtype=np.int32)
    row=np.arange(len(f))[:,None]
    for _ in range(int(np.asarray(w["depth"]).item())):
        below=f[row,features_idx[trees,index]]<=thresholds[trees,index]
        index=np.where(below,left[trees,index],right[trees,index])
    votes=leaves[trees,index].reshape(len(f),-1,3)
    hist=softmax(w["bias"]+votes.sum(1))
    linear=softmax((f-w["mu"])/w["scale"]@w["coef"].T+w["intercept"])
    return hist,linear


class Conservative:
    def __init__(self,directory=DEFAULT):
        root=Path(directory)
        self.info=json.loads((root/"fit.json").read_text(encoding="utf8"))
        weights=root/"weights.npz"
        if sha256(weights.read_bytes()).hexdigest()!=self.info["weights"]:
            raise ValueError("model checksum")
        if sha256(Path(__file__).read_bytes()).hexdigest()!=self.info["implementation"]:
            raise ValueError("wrong feature or threshold implementation")
        with np.load(weights,allow_pickle=False) as arrays: self.w=dict(arrays)
        self.cut=self.info["cut"]
        if self.cut not in MARGINS: raise ValueError("invalid margin")

    def predict(self,x):
        if x.ndim!=3 or x.shape[1:]!=(171,58) or not len(x):
            raise ValueError("expected complete [N,171,58] history")
        # x[...,20] records the actual strategy tick divided by 120.
        dx=x[:,:,20]*120.-.6*np.arange(171)
        if (dx<-.0001).any() or (dx>=.1501).any(): raise ValueError("wrong history clock")
        a,b=predict_arrays(features(x),self.w)
        if not np.isfinite(a+b).all(): raise ValueError("non-finite output")
        return a,b

    def propose(self,x,stage):
        hist,linear=self.predict(x)
        permitted=gate(x,stage)
        act=decide(hist,linear,permitted,self.cut)
        return dict(status=.5*(hist+linear),eligible=permitted,probe=act,
                    veto=permitted&(act==0),support=margin(hist,linear))
