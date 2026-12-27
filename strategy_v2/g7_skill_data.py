"""Executed opponent skill labels, never used as model features."""
import numpy as np
from strategy_v2.g7_data import OUT,FT,SEEDS,checked


def labels(d,stage):
    current=[]
    for tag in SEEDS:
        if tag.startswith(stage):
            with np.load(OUT/(tag+".npz"),allow_pickle=False) as f:
                v=f["skills"][:,:,FT,1]
                checked((v==v[:1]).all(),"Fork rival skill changed before response")
                current.append(v[0])
    k=d["eligible"]&d["keep"]
    q=np.concatenate(current)[k]
    executed=d["skill"][k]
    first=np.where(q<0,12,q)
    after=np.where(d["cmd"][k]>=5,13,np.where(executed<0,12,executed))
    changed=np.where((after[:,:1]<13)&(after[:,1:]<13),(after[:,:1]!=after[:,1:]).astype(int),2)
    return first,after,changed
