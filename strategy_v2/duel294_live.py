"""Early action adapter for the controlled comparison of per-action heads, no actuation."""
from functools import lru_cache
import numpy as np
from strategy_v2.anticipate294 import ROOT,read,digest,choose,check,session,OUTPUTS
OUT=ROOT/"results/duel294"

@lru_cache(maxsize=2)
def model(name):
    if name not in ("dueling","blind"):raise ValueError("model")
    config=read(OUT/(name+".json"))
    if config["protocol"]!=digest(OUT/"design.json"):raise ValueError("protocol")
    return session(OUT,name+".onnx",config,"onnx")

def outputs(x,plan,name="dueling"):
    n=len(x)
    if not n or x.shape!=(n,11,58) or plan.shape!=(n,16):raise ValueError("history")
    if any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in (x,plan)):raise ValueError("finite float32")
    m=model(name)
    lists=[m.run(list(OUTPUTS),{"x":x[i],"plan":plan[i]}) for i in np.array_split(np.arange(n),n//256+1)]
    z={k:np.concatenate(a) for k,a in zip(OUTPUTS,zip(*lists))}
    check(z)
    # Unsupervised response channels are disabled in the blind branch. Never display them as predictions.
    return z if name=="dueling" else {k:z[k] for k in ("credit","warning")}

def predict(x,plan,name="dueling"):
    y=outputs(x,plan,name)
    return choose(y,x[:,-1,6]>.5)

def verify():
    with np.load(ROOT/"results/anticipate294/shadow.npz") as f:x=f["x"];p=f["plan"]
    for name in ("dueling","blind"):
        with np.load(OUT/(name+"_hold.npz")) as z:a=z["actions"]
        assert np.array_equal(predict(x,p,name),a)
        small=x[:20].copy()
        small[:,-1,6]=0.
        assert not predict(small,p[:20],name).any()
        if name=="blind":assert set(outputs(small,p[:20],name))=={"credit","warning"}
        print(name,np.bincount(a,minlength=5))
if __name__=="__main__":verify()
