"""Side-normalized local features shared by on-board CPU code and the trainer."""
import numpy as np
from strategy_v2.flow_features import encode

def features(x,tracks,side,stage,first,second,late):
    # This takes only the per-side camera belief, not a board, a trajectory ID or the referee.
    n=len(x)
    if x.shape!=(n,11,58) or x.dtype!=np.float32 or not n or not np.isfinite(x).all():raise ValueError("history")
    if tracks.shape!=(n,32,9) or tracks.dtype!=np.float32:raise ValueError("tracks")
    if not all(v.shape==(n,) for v in (stage,side,first,second)):raise ValueError("batch")
    if not np.isin(stage,np.arange(10)).all() or not np.isin(side,[0,1]).all():raise ValueError("stage or side")
    if not np.isin(first,[0,1,2]).all() or not np.isin(second,[0,1,2]).all():raise ValueError("action")
    if not late and second.any():raise ValueError("future action at 105")
    # Reuse the 14-channel piece encoder from the existing flow policy.
    car=np.zeros((n,7),np.float32)
    car[:,0]=np.where(side==0,x[:,-1,0],1.-x[:,-1,0])*3000.
    car[:,1]=x[:,-1,1]*1000.+1000.
    blank=lambda *dims:np.zeros((n,*dims),np.float32)
    pieces,_=encode(np,tracks,blank(122),blank(12,12),car,blank(5),side,blank(),blank(),blank(2),blank())
    if not np.isfinite(pieces).all():raise ValueError("nonfinite observation")
    one=np.eye(3,dtype=np.float32)
    meta=np.column_stack((np.eye(10,dtype=np.float32)[stage.astype(int)],one[first.astype(int)],one[second.astype(int)],np.full(n,late))).astype("f")
    return np.concatenate((x,x[:,:,:8]-x[:,0:1,:8]),axis=2),pieces,meta

KEYS=("pair","change","returns","risk","score","spread")
def decide(value,fresh,late,mode="reserve"):
    # Evaluate pairs (a_105, a_111). For a late query only the leading three columns are valid.
    p,shift,returns,risk,score,spread=value
    size=3 if late else 9
    if fresh.shape!=(len(p),):raise ValueError("wrong shape")
    gain=(returns[:,:,4]-returns[:,:,0])+.5*(returns[:,:,3]-returns[:,:,1])
    loss=score[:,:,0]-score[:,:1,0]
    cost=score[:,:,3]-score[:,:1,3]
    adjusted=gain-.40*spread-.15*np.maximum(risk-risk[:,:1],0.)
    if mode in ("reserve","clear_only","single","late","commit"):
        adjusted-=.08*np.maximum(loss,0.)+.04*np.maximum(cost,0.)
    elif mode=="raw":adjusted=gain
    elif mode!="plain":raise ValueError(mode)
    adjusted[:,0]=0.
    valid=np.arange(9)<size
    if mode=="clear_only":valid&=(np.arange(9)%3!=2)&(np.arange(9)//3!=2)
    if mode=="single" and not late:valid&=np.arange(9)%3==0
    q=np.where(valid[None],adjusted,-1.e6)
    best=q.argmax(1)
    best=np.where(fresh&(q.max(1)>(0 if mode=="raw" else .025)),best,0)
    if (mode=="late" and not late) or (mode=="single" and late):best*=0
    return best,q
