"""Portable 36 s strategy selection, NumPy only.

The returned integer identifies a deployed controller, not an early action.
Keep that controller throughout the match. At later checkpoints recompute
its action from its own current local state. Whole handles all endings.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/finish294"
CONTROLLERS = ("whole","early_tree","anticipate")
HEADS = ("win_delta_tree","win_delta_gru","alert_delta_tree","alert_delta_gru",
         "win_whole","alert_whole")
METHODS = ("whole","stump","cart","extra","joint","forest")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def features(x,plan):
    x = np.asarray(x,dtype=np.float32)
    plan = np.asarray(plan,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(11,58) or not len(x) or plan.shape!=(len(x),16):
        raise ValueError("local 11x58 tape and 16-element own plan per sample")
    if not np.isfinite(x).all() or not np.isfinite(plan).all():
        raise ValueError("non-finite state")
    if not np.allclose(120*x[:,:,20],np.arange(11)[None]*.60+30.,atol=1.e-4,rtol=0):
        raise ValueError("expected 30.0..36.0 s observations spaced 600 ms")
    if not np.isin(x[:,:,6],(0.,1.)).all() or not np.isin(plan[:,0],np.arange(10)).all():
        raise ValueError("invalid sensor readiness or plan stage")
    # Same sensor transformations in every fold and on board. A fixed axis
    # order avoids float32 reduction changes when a single item is streamed.
    h = np.ascontiguousarray(x)
    return np.column_stack((h[:,-1],h[:,-1]-h[:,0],h.mean(1,dtype=np.float64),
                            h.std(1,dtype=np.float64),plan)).astype(np.float32)


def walk(x,w):
    """Concatenated variable-size trees, float32 features, float64 cuts and values."""
    out = []
    for offset in range(0,len(x),128):
        q = x[offset:offset+128]
        node = w["root"][None]
        row = np.arange(len(q))[:,None]
        for _ in range(int(w["depth"])):
            go = q[row,w["column"][node]]<=w["threshold"][node]
            node = np.where(go,w["left"][node],w["right"][node])
        node = np.broadcast_to(node,(len(q),len(w["root"])))
        out.append(w["value"][node].mean(1))
    return np.concatenate(out)


def choose(pred,fresh):
    """Expected #wins is primary. An alternative must not raise predicted match risk."""
    g = np.where(pred[:,2:4]<=0,pred[:,:2],-np.inf)
    arm = np.column_stack((np.zeros(len(pred)),g)).argmax(1)
    return np.where(fresh,arm,0).astype(np.int64)


@lru_cache(maxsize=6)
def _load(folder,name):
    folder = Path(folder)
    info = read(folder/"model.json")
    if name=="selected":
        name = info["selected"]
    if name not in METHODS:
        raise ValueError(name)
    # Even when whole is selected keep a shadow forecast available.
    file = ("joint" if name=="whole" else name)+".npz"
    if sha(folder/file)!=info["weights"][file]:
        raise ValueError("damaged forest")
    with np.load(folder/file,allow_pickle=False) as z:
        return name,dict(z)


def forecast(x,plan,*,method="selected",folder=OUT):
    obs = features(x,plan)
    name,w = _load(str(Path(folder).resolve()),method)
    y = walk(obs,w)
    fresh = np.asarray(x)[:,-1,6]>.5
    pick = choose(y,fresh) if name!="whole" else np.zeros(len(y),np.int64)
    dw = np.column_stack((np.zeros(len(y)),y[:,:2]))
    da = np.column_stack((np.zeros(len(y)),y[:,2:4]))
    return dict(method=name,controller=pick,win_delta=dw,alert_delta=da,
                win=np.clip(y[:,4:5]+dw,0,1),alert=np.clip(y[:,5:6]+da,0,1),
                forecast_method="joint" if name=="whole" else name)


def predict(x,plan,*,method="selected",folder=OUT):
    return forecast(x,plan,method=method,folder=folder)["controller"]


def choose_command(controller,proposed):
    """Route existing shift294_trial.decide(x_now, plan_now) at 36, 60 and 90 s."""
    i = np.asarray(controller)
    a = np.asarray(proposed)
    if (i.ndim!=1 or a.shape!=(len(i),3) or i.dtype.kind not in "iu" or
        a.dtype.kind not in "iu" or a[:,0].any() or not np.isin(i,np.arange(3)).all() or
        not np.isin(a,np.arange(5)).all()):
        raise ValueError("expected strategy ids [0..2], proposals [n,3] in 0..4")
    return a[np.arange(len(i)),i].astype(np.int64)


if __name__=="__main__":
    with np.load(OUT/"one_car.npz",allow_pickle=False) as f:
        y = forecast(f["x"],f["plan"])
        np.testing.assert_array_equal(y["controller"],f["controller"])
        np.testing.assert_allclose(y["win_delta"],f["win_delta"],atol=1.e-10)
        print(y["method"],CONTROLLERS[y["controller"][0]],"win delta",y["win_delta"][0],
              "alert delta",y["alert_delta"][0])
