"""Secondary experimental transfer. Input is local motion, never the physics domain tag."""
from pathlib import Path
import numpy as np
from strategy_v2.g11_policy import OUT,read_model,predict


def motion(x):
    """Five measured 150 ms displacements, previous commands and command-tracking error."""
    v=np.asarray(x,np.float32)
    if v.ndim!=3 or v.shape[1:]!=(5,53) or not np.isfinite(v).all():
        raise ValueError("Motion history")
    gap=v[:,:,40:42]-150.*v[:,:,42:44]
    return np.column_stack([v[:,:,40:44].reshape(len(x),-1),gap.reshape(len(x),-1),abs(gap).mean(1),gap.std(1)])


def transfer(self_pose,features,t,root=OUT):
    """Diagnostic gains for the two specialists and two combinations."""
    prefix=Path(root)
    q=[predict(features,read_model(prefix/(name+str(t)+".npz")))[:,0] for name in ("std_","dr_")]
    gate=predict(motion(self_pose),read_model(prefix/("tag_"+str(t)+".npz")))[:,0]
    return dict(standard=q[0],random=q[1],score=gate,minimum=np.minimum(*q),average=.5*(q[0]+q[1]),
                soft=(1.-gate)*q[0]+gate*q[1])
