"""Secondary opponent geometry study. Camera only, constant velocity references."""
import numpy as np


def lane(history,tracks,side):
    x=np.asarray(history,np.float32)
    tr=np.asarray(tracks,np.float32)
    s=np.asarray(side)
    n=len(x)
    if x.ndim!=3 or x.shape[1]!=5 or x.shape[2]<53 or tr.shape!=(n,32,6) or s.shape!=(n,):
        raise ValueError("Five local frames and current tracks required")
    if not np.isfinite(x).all() or not np.isfinite(tr).all() or not np.isin(s,[0,1]).all():
        raise ValueError("Invalid lane data")
    view=x[:,:,11]>.5
    rx=np.where(view,x[:,:,0]-x[:,:,12],1500.)
    ry=np.where(view,x[:,:,20]+x[:,:,21],0.)
    vx=np.where(view,x[:,:,14],0.)
    vy=np.where(view,x[:,:,22],0.)
    current=x[:,-1]
    fields=[current,rx,ry,vx,vy,view,ry+.30*vy,ry+.60*vy]
    valid=(s[:,None]!=tr[:,:,2])&(tr[:,:,2]==(1-s[:,None]))&(tr[:,:,4]>=0.)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.60)
    tx=np.where(s[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    ty=tr[:,:,1]-1000.
    for rate in (0.,.30,.60):
        px=rx[:,-1,None]+rate*vx[:,-1,None]
        py=ry[:,-1,None]+rate*vy[:,-1,None]
        gap=np.hypot(np.maximum(np.abs(tx-px)-147.,0.),np.maximum(np.abs(ty-py)-147.,0.))-33.5
        for half in (ty<0.,ty>=0.):
            good=valid&half&view[:,-1,None]
            closest=np.where(good,gap,800.).min(1)
            count=((gap<=180.)&good).sum(1)
            corridor=np.where(good&(np.abs(ty-py)<=175.)&(tx>=px),tx-px,900.).min(1)
            fields.extend((closest,count,corridor))
    return np.column_stack(fields).astype(np.float32)
