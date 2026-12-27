"""Frechet-bounded 2x2 tables, descriptive only. No route selection or fitting."""
import numpy as np

def reconcile(base,action,arm_only,base_only):
    """Least squares projection of two one-sided event probabilities with fixed marginals.
    Order: neither, action only, base only, both. Values are estimates.
    """
    a=np.asarray(np.broadcast_arrays(base,action,arm_only,base_only),dtype=np.float64)
    if not ((0<=a)&(a<=1)).all(): raise ValueError("need probabilities")
    u,v,x,y=a
    # p11 is the only free cell. Minimize (v-p11-x)^2+(u-p11-y)^2.
    both=np.clip(.5*(v-x+u-y),np.maximum(0.,u+v-1.),np.minimum(u,v))
    return np.clip(np.stack([1-u-v+both,v-both,u-both,both],axis=-1),0.,1.)

def view(q):
    data={}
    for key,idx,j in (("draw",2,0),("recall",3,1)):
        new=reconcile(q[0,1,6+j],q[idx,1,6+j],q[idx,1,8+j],q[idx,1,10+j])
        data[key]=dict(zip(("neither","action_only","base_only","both"),new.tolist()))
    return data
