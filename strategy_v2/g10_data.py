"""Archived Gold PPO only. Label the next contact and counterfactual rival command contrasts."""
import numpy as np
from strategy_v2.g9_data import ROOT,checked,read,digest,save,audit,SEEDS,STEPS,N,RECORD,plate_bits,commands,source_hashes
from strategy_v2.g10_inputs import TIMES,BENCH,SIZES,vision,encode,pads

OUT=ROOT/"results"/"g10"
SLOTS=np.asarray(TIMES)-RECORD


def features(z,side):
    # This function has no dependency on exact positions, identity or opponent commands.
    tr=z["tracks"][0]
    poses=z["local"][0]
    me=z["cmd"][0,:,:,0]
    prev=vision(poses[:,0],tr[:,0],side)
    x=[]
    for t,j in zip(TIMES,SLOTS):
        f=vision(poses[:,j],tr[:,j],side)
        x.append(encode(t,prev,f,tr[:,j],side,me[:,j-1]))
        prev=f
    force=z["pressure"][0,np.arange(N),:,side].sum(-1)
    return np.stack(x,1),force


def truth(z,side):
    ii=np.arange(N)
    s=SLOTS
    live=z["active"][0]
    ongoing=live[:,s+4]
    touch=z["contact"][0,ii,:,side]
    rival=z["contact"][0,ii,:,1-side]
    own=z["colors"]==side[:,None]+1
    q=z["qpos"][0]
    disk=q[:,:,4:].reshape(N,q.shape[1],32,3)
    active=live[:,s]
    def attached(t):
        # At t<16 the left edge of the history is missing; exclude those labels from the loss.
        ids=touch[:,t]&touch[:,t-4]&own[:,None,:]
        held=np.logical_and.reduce([touch[:,t-j] for j in range(5)])&own[:,None,:]
        dx=1000.*(disk[...,0][:,t-4]-disk[...,0][:,t])*(1.-2.*side[:,None,None])
        progress=(ids&(dx>=60.)).any(2)
        return ids.any(2),progress,(held&(dx>=60.)).any(2)
    same,progress,unbroken=attached(np.maximum(s,4))
    _,next_progress,next_unbroken=attached(s+4)
    won=z["winner"][0]==side
    current=(touch[:,s]&own[:,None,:]).any(2)
    binary=np.stack([current,progress,same&~progress,ongoing&next_progress,unbroken,ongoing&next_unbroken,
                     np.broadcast_to(won[:,None],active.shape)],2)
    # First new own-colour piece for the opponent. Current contacts do not count again.
    event=np.zeros(active.shape,np.int64)
    for j in range(1,5):
        hit=rival[:,s+j]&~rival[:,s]&~own[:,None,:]&live[:,s+j,None]
        lower=(hit&(disk[...,1][:,s+j]<1.)).any(-1)
        upper=(hit&(disk[...,1][:,s+j]>=1.)).any(-1)
        event=np.where(event==0,lower.astype(int)+2*upper,event)
    event=np.where((event==0)&~ongoing,4,event)
    oy=q[ii,:,2*(1-side)+1]
    dy=oy[:,s+4]-oy[:,s]
    drift=np.where(~ongoing,3,np.where(dy<=-.1,1,np.where(dy>=.1,2,0)))
    directions=commands(z["cmd"][:,:,:,1][:,:,s+4],side)
    direction=np.where(ongoing,directions[0],5)
    reaction=np.full((*active.shape,3),-1,np.int64)
    for j,(t,arm) in enumerate(((20,2),(24,3),(24,4))):
        i=TIMES.index(t)
        common=z["active"][arm,:,s[i]+4]&ongoing[:,i]
        st=z["state"][0,:,int(t==24)]
        ids=st[:,:3].argmin(1)
        fastest=np.array([0,2,10])[ids]
        m=(st[:,:3].min(1)<1.e4)&~((st[:,4]==fastest)&(st[:,5]>0))
        if arm==4:
            x=z["local"][0,:,s[i]]
            m=(x[:,0]>420.)&(x[:,0]<2300.)&(x[:,15]>455.)
        reaction[:,i,j]=np.where(common&m,directions[arm,:,i]!=directions[0,:,i],-1)
    return dict(binary=binary,event=event,drift=drift,direction=direction,response=reaction,active=active)


def one(tag):
    z,k=audit(tag)
    side=np.arange(N)%2
    x,force=features(z,side)
    fields=truth(z,side)
    fields["active"]&=k[:,None]
    checked(np.isfinite(x).all() and np.isfinite(force).all(),"Bad data")
    return dict(x=x,force=force,board=z["board"],side=side,domain=np.full(N,int(tag.endswith("_dr"))),**fields)


def load(split):
    checked(split in ("train","test"),"Dataset")
    ds=[one(tag) for tag in SEEDS if tag.startswith(split)]
    return {k:np.concatenate([d[k] for d in ds]) for k in ds[0]}


def values(d,sensor=True,**kwargs):
    if not sensor:
        return d["x"]
    h=pads(plate_bits(d["force"],**kwargs)[:,SLOTS],d["side"])
    return np.concatenate((d["x"],h),-1)


def labels(d):
    return np.concatenate([d["binary"],np.eye(SIZES[1])[d["event"]],np.eye(SIZES[2])[d["drift"]],
                np.eye(SIZES[3])[d["direction"]],d["response"]],2).astype(np.float32)
