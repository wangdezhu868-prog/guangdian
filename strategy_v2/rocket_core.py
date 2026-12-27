"""Multivariate MiniRocket adaptation, independent NumPy inference.

Based on Dempster, Schmidt & Webb's 84 length-nine kernels, random channel
subsets, quantile biases and alternating boundaries. Each fit sees only a
single prefix length. No future padding or future normalization.
https://github.com/angus924/minirocket/blob/main/code/minirocket_multivariate.py
"""
import hashlib
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"results"/"adapt"
OUT=ROOT/"results"/"rocket"
KEYS=("mean","scale","channel","step","weight","pad","offset","bias")
TICKS=(134,176,224,296,376,472,632)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    if path.exists() and read(path)!=value:
        raise ValueError("Locked record changed: "+str(path))
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


def sigmoid_multiclass(values):
    z=np.asarray(values,np.float64)
    y=np.exp(z-z.max(-1,keepdims=True))
    return y/y.sum(-1,keepdims=True)


def prefix(tape,tick):
    if tick not in TICKS or len(tape)<=tick//2:
        raise ValueError("Provide the full observed prefix including the current frame")
    x=np.asarray(tape[:tick//2+1],np.float64)
    if x.shape!=(tick//2+1,32) or not np.isfinite(x).all():
        raise ValueError("Invalid tape")
    return x


def convolution(x,channel,step,weight):
    t=len(x)
    c=len(step)
    rows=np.arange(c)
    projected=np.zeros((c,t),np.float64)
    for j in range(channel.shape[1]):
        mask=channel[:,j]>=0
        projected[mask]+=x[:,channel[mask,j]].T
    result=np.zeros_like(projected)
    for d in np.unique(step):
        sub=rows[step==d]
        signal=np.pad(projected[sub],((0,0),(4*d,4*d)))
        part=np.zeros((len(sub),t))
        for j in range(9):
            part+=signal[:,j*d:j*d+t]*weight[sub,j,None]
        result[sub]=part
    return result


def feature(x,m):
    z=(x-m["mean"])/m["scale"]
    response=convolution(z,m["channel"],m["step"],m["weight"])
    length=len(z)
    value=np.empty(len(m["bias"]),np.float64)
    for d in np.unique(m["step"]):
        for cropped in (0,1):
            ids=np.flatnonzero((m["step"]==d)&(m["pad"]==cropped))
            k=4*d if cropped else 0
            cols=m["offset"][ids,None]+np.arange(m["offset"][ids[0]+1]-m["offset"][ids[0]])
            value[cols]=(response[ids,None,k:length-k]>m["bias"][cols,None]).mean(-1)
    return value


def predict(tape,tick,model):
    x=prefix(tape,tick)
    z=feature(x,model)
    logits=z@model["coef"]+model["intercept"]
    return sigmoid_multiclass(logits/float(model["temperature"]))


class Style:
    def __init__(self,folder=OUT):
        lock=read(folder/"lock.json")
        self.models={}
        for tick in TICKS:
            path=folder/f"head_{tick}.npz"
            if digest(path)!=lock["artifacts"][path.name]:
                raise ValueError("Parameters changed")
            with np.load(path,allow_pickle=False) as p:
                self.models[tick]=dict(p)
        self.roles=lock["roles"]
        self.payoff=np.asarray(lock["payoff"])
    def __call__(self,tape,tick):
        p=predict(tape,tick,self.models[tick])
        value=float(p@self.payoff)
        return p,value,"gain" if value>=0. else "read"
