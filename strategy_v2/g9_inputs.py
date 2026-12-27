"""Hardware-equivalent observations. Only delayed four bits reach the deployed models."""
import numpy as np
from strategy_v2.g8_inputs import decision

FACES=("front","left","back","right")
START=12
STEPS=(20,24,28,32,36,40,44)
ON=.06
MAX_AGE=180.


def plate_bits(total,on=ON,delay=1,scale=1.,miss=0.,spurious=0.,seed=109):
    """Simulate mechanical state at 150ms samples. Input has no object identities."""
    total=np.asarray(total)
    if total.ndim!=3 or total.shape[-1]!=4 or not np.isfinite(total).all() or delay<0:
        raise ValueError("Need finite [trials,ticks,4] total face loads")
    state=np.zeros((len(total),4),bool)
    out=np.zeros(total.shape,bool)
    rng=np.random.default_rng(seed)
    for t in range(total.shape[1]-delay):
        v=total[:,t]*scale
        state=(v>=on)|(state&(v>on*.5))
        out[:,t+delay]=(state&(rng.random(state.shape)>=miss))|((~state)&(rng.random(state.shape)<spurious))
    return out


def features(frames,st,side,cmd,pads,use_touch=True):
    """Three local frames, four preceding commands, and last four available pad samples."""
    x,allowed,fast=decision(frames,st)
    cmd=np.asarray(cmd,np.float32)
    pads=np.asarray(pads)
    side=np.asarray(side)
    if cmd.shape!=(len(x),4,2) or pads.shape!=(len(x),4,4) or side.shape!=(len(x),):
        raise ValueError("G9 missing command or touch history")
    if not np.isfinite(cmd).all() or not np.isin(pads,[0,1]).all() or not np.isin(side,[0,1]).all():
        raise ValueError("G9 invalid observations")
    # For red, home is west (-x). For white, home is east (+x). Y retains the field sign.
    home=np.where(side==0,2,0)
    idx=np.arange(len(x))
    pad=pads[idx]
    rotated=np.stack([pad[idx,:,home],pad[:,:,1],pad[idx,:,2-home],pad[:,:,3]],-1)
    cx=np.where(side[:,None]==0,-cmd[:,:,0],cmd[:,:,0])
    own=np.stack([cx,cmd[:,:,1]],-1)
    base=np.column_stack((x,own.reshape(len(x),-1)))
    if use_touch:
        base=np.column_stack((base,rotated.reshape(len(x),-1),rotated.sum(1),
                (rotated[:,1:]!=rotated[:,:-1]).sum(1),cx[:,-1]*rotated[:,-1,0]))
    now=frames[:,-1]
    follow=(now[:,0]>420.)&(now[:,0]<2300.)&(now[:,15]>455.)
    return base.astype(np.float32),np.column_stack((allowed[:,0],follow)),fast
