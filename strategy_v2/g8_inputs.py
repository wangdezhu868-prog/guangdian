"""Own camera, odometry and local route planner only. No MuJoCo inputs."""
import numpy as np
from strategy_v2.g7_options import FEATURES as BASIC

EXTRA=("own_gap","own_forward","own_dy","own_age","own_edge_count","other_gap","other_edge_count",
       "home_face_count","home_face_other","nearby_unknown","visible_near","offset_nearest_home")
FIELDS=(*BASIC,*EXTRA)
STEPS=(20,24,28,32,36,40,44)
SKILLS=(0,2,10)


def vision(local,tr,side):
    """Nearest apparent plate clearance to a 67 mm disc, 294 mm square plate, in mm."""
    x=np.asarray(local,np.float32)
    tr=np.asarray(tr,np.float32)
    s=np.asarray(side)
    sign=np.where(s==0,1.,-1.)
    if x.ndim!=2 or x.shape[1]!=len(BASIC) or tr.shape[:2]!=(len(x),32) or tr.shape[-1]<6:
        raise ValueError("Need local frame and 32 camera tracks")
    if not np.isfinite(x).all() or not np.isfinite(tr[:,:,:6]).all():
        raise ValueError("Invalid camera frame")
    depth=np.where(s[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    front=x[:,0,None]-depth
    dy=tr[:,:,1]-(1000.+x[:,20,None])
    age=tr[:,:,4]
    fresh=(age>=0)&(age<.61)&(tr[:,:,5]>=.60)
    own=fresh&(tr[:,:,2]==s[:,None])
    other=fresh&(tr[:,:,2]==(1-s[:,None]))
    gap=np.hypot(np.maximum(abs(front)-147.,0.),np.maximum(abs(dy)-147.,0.))-33.5
    edge=abs(gap)<=35.
    home=(front>130.)&(front<290.)&(abs(dy)<=170.)
    near=gap<160.
    idx=np.arange(len(s))
    j=np.where(own,gap,1.e5).argmin(1)
    any_own=own.any(1)
    extra=np.stack([np.where(own,gap,900.).min(1),np.where(any_own,front[idx,j],1000.),
              np.where(any_own,dy[idx,j],1000.),np.where(any_own,age[idx,j],1.),(own&edge).sum(1),
              np.where(other,gap,900.).min(1),(other&edge).sum(1),(own&home).sum(1),(other&home).sum(1),
              (fresh&~(own|other)&near).sum(1),(fresh&near).sum(1),np.where(home&own,abs(dy),600.).min(1)],1)
    return np.column_stack((x,extra)).astype(np.float32)


def decision(frames,state):
    f=np.asarray(frames,np.float32)
    st=np.asarray(state,np.float32)
    if f.ndim!=3 or f.shape[1:]!=(3,len(FIELDS)) or st.shape!=(len(f),6) or not np.isfinite(st).all() or not np.isfinite(f).all():
        raise ValueError("Three G8 frames and six planner values required")
    eta=st[:,:3]
    mask=eta<1.e4
    first=np.where(mask,eta,1.e4).argmin(1)
    skills=np.array(SKILLS)[first]
    same=skills==st[:,3]
    switch=st[:,5]>0
    already=(skills==st[:,4])&switch
    eligible=np.column_stack([mask.any(1)&~already,st[:,3]>=0])
    feat=np.column_stack((f.reshape(len(f),-1),np.minimum(eta,12.),mask,
                       st[:,3:],first,same,np.where(switch,st[:,4]!=st[:,3],False)))
    return feat.astype(np.float32),eligible,skills


def history3(frames):
    h=np.asarray(frames,np.float32)
    if h.ndim!=3 or h.shape[1]!=3 or h.shape[2]!=len(FIELDS) or not np.isfinite(h).all():
        raise ValueError("Three local frames are required")
    return h.reshape(len(h),-1)
