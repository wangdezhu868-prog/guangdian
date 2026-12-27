"""Pure numpy transforms and frozen action routing. Simulation labels are not inputs."""
import numpy as np
from strategy_v2.pulse_rule import scores
from strategy_v2.watch_alt import gate
LABELS=("pair","direction","change","effect","winpair","alert","zone","mix","spread")
ARM_INDEX=np.array([[0,0,0],[1,4,5],[2,6,7]],int)
def release(x,stage,ok,delta):
    old=gate(x,stage)&ok
    extra=(stage==8)&ok&~old&(delta[:,1]>0)&(delta[:,1]>delta[:,0])
    return old.astype(int)+2*extra.astype(int)

def prior(y,tree,arm):
    if not np.isin(arm,[1,2]).all():raise ValueError("arm")
    ix=np.arange(len(arm))
    wait,gain=scores(y)
    return np.column_stack((arm==1,arm==2,y[0],wait,gain,tree[:,:2],
             y[2][:,0].reshape(len(arm),-1),y[2][ix,arm].reshape(len(arm),-1),
             y[3][ix,arm-1],y[4][ix,arm-1].reshape(len(arm),-1),y[5],y[6])).astype(np.float32)
WIDTH=2+3+1+2+2+30+3+24+3+2

def align(x,p):
    if (x.ndim!=3 or x.shape[2]!=58 or not 1<=x.shape[1]<=11 or p.shape!=(len(x),WIDTH) or
        x.dtype!=np.float32 or p.dtype!=np.float32 or not np.isfinite(x).all() or not np.isfinite(p).all()):
        raise ValueError("bad observations")
    shift=x[:,:,:8]-x[:,0:1,:8]
    return np.concatenate((x,shift,np.broadcast_to(p[:,None],(len(x),x.shape[1],WIDTH))),2).astype(np.float32)
def utility(out):
    a=out[4]
    return ((a[:,:,:,2]+a[:,:,:,1]*.5).sum(-1)-(a[:,:,2,:]+a[:,:,1,:]*.5).sum(-1))
def choose(y,fresh):
    ga=utility(y)
    # Risk adjustment is limited to increases over continuing, never reward additional contact.
    val=ga-.35*y[-1]-.15*np.maximum(y[5][:,1:]-y[5][:,:1],0)
    weak=np.where(fresh&(ga.max(1)>0.),ga.argmax(1)+1,0)
    main=np.where(fresh&(val.max(1)>.025),val.argmax(1)+1,0)
    return main,weak,val
