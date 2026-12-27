"""Replay only the RNG prefix for scene(seed,target=False,pose=...)."""
import numpy as np
from rival_vision.scenes import W,H,FX,FY,project,intrinsics
import cv2
M=intrinsics(31,240,1)


def layout(seed):
    r=np.random.default_rng(seed)
    u=r.uniform
    u(195,299);u(202,299)
    far=u(1200,2950)
    l=u(350,1620)
    r.integers(115,233,3);r.random();r.integers(34,231,3)
    r.choice([[41,45,200],[226,226,226],[201,83,45]])
    r.integers(40,193,3)
    for _ in range(r.integers(2,10)):
        r.integers([0,0],[W,23]);u(5,68);u(3,14);r.integers(0,255,3)
    n=int(r.integers(6,33))
    return far,l,np.c_[u(165,far-45,n),u(45-l,1955-l,n)]


def zdisks(xy):
    z=np.zeros((H,W),np.float32)
    p=np.c_[xy,np.full(len(xy),17.)]
    uv=project(p,M)
    d=p@M[2,:3]+M[2,3]
    for i in np.argsort(-d):
        a,b=uv[i]
        if a < -25 or a>W+25 or b>H+22: continue
        rx=max(1,round(33.5*FX/d[i]))
        ry=max(1,round(33.5*FY*223/d[i]**2))
        for offset in (0,max(1,ry//3)):
            cv2.ellipse(z,(int(a),int(b)+offset),(rx,ry),0,0,360,1./d[i],-1)
    return z
