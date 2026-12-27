"""Targets calculated from physics and opponent commands after feature extraction."""
import numpy as np
from strategy_v2.g9_data import FT,STEPS,build,commands
from strategy_v2.g9_live import diag_input


def stage(d,bits,j,touch=True):
    x,m,fast=build(d,bits,j,touch)
    actions=[2] if j==0 else [3,4]
    gain=d["win"][:,actions]-d["win"][:,:2].mean(1,keepdims=True)
    return x,m[:,:len(actions)],gain


def response(d,j):
    routes=[2] if j==0 else [3,4]
    slot=FT+4*j+4
    cmd=commands(d["rival_cmd"].transpose(1,0,2,3)[:,:,slot:slot+1],d["side"])[:,:,0].T
    compare=(cmd[:,routes]!=cmd[:,:1]).astype(int)
    ok=d["active"][:,routes,j+1]&d["active"][:,0,j+1,None]
    return np.where(ok,compare,2)


def diagnostic(d,bits,j,touch=True):
    x,_,_=build(d,bits,j,touch)
    v=d["active"][:,0,j]&d["keep"]
    y=d["labels"][:,0,j]
    after=d["labels"][:,0,j+1]
    live=d["active"][:,0,j+1]
    w=d["win"][:,0]>0
    pending=d["pending"][:,0]>0
    labels=np.column_stack((y,y[:,2]&~y[:,3],live&after[:,3],live&after[:,2]&~after[:,3],live&~after[:,2],
                           ~live&w,~live&~w&~pending,~live&pending,w))
    return diag_input(x[v],STEPS[j]),labels[v].astype(float),v
