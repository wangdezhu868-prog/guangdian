"""Local-only race option. Compatible with the embedded NumPy runtime.

Uses a fixed-horizon commitment (options framework) and a moving target
on the desired return line, as in the G3 lookahead controller. A separate
paired outcome model decides whether to commit. Inputs are millimetres.
"""
import numpy as np

START,STOP=26,42
FEATURES=("depth","offset_abs","toward_600ms","lateral_600ms","own_near","own_strip","own_ahead",
          "other_strip","best_dx","best_dy","nearest_age","seen_rival","rival_forward","rival_lateral",
          "rival_speed","rival_proximity","active_return","active_blitz","waypoint_progress","pushing")


def observe(cars,kin,tr,side,prev,skill,meta):
    """Side-normalized local features. Previous is our pose measured four ticks ago."""
    sign=np.where(side==0,1.,-1.).astype(np.float32)
    depth=np.where(side==0,cars[:,0],3000.-cars[:,0])
    offset=cars[:,1]-1000.
    dx=sign[:,None]*(cars[:,0,None]-tr[:,:,0])
    dy=abs(cars[:,1,None]-tr[:,:,1])
    fresh=(tr[:,:,4]>=0.) & (tr[:,:,4]<.61) & (tr[:,:,5]>=.60)
    own=fresh & (tr[:,:,2]==side[:,None])
    other=fresh & (tr[:,:,2]==(1-side[:,None]))
    ahead=(dx>70.) & (dx<850.)
    strip=ahead & (dy<=175.)
    near=strip & (dx<320.)
    best=np.where(ahead & own,dx+2*dy,1e6).argmin(1)
    i=np.arange(len(side))
    found=(ahead&own).any(1)
    seen=(kin[:,0]>=0.) & (kin[:,4]<.75)
    ox=sign*(cars[:,0]-kin[:,0])
    oy=abs(cars[:,1]-kin[:,1])
    close=np.maximum(abs(ox),oy)
    return np.stack((depth,abs(offset),sign*(prev[:,0]-cars[:,0]),abs(cars[:,1]-prev[:,1]),
           (own&near).sum(1),(own&strip).sum(1),(own&ahead).sum(1),(other&strip).sum(1),
           np.where(found,dx[i,best],1000.),np.where(found,dy[i,best],1000.),
           np.where(found,tr[i,best,4],1.),seen,np.where(seen,ox,2500.),np.where(seen,oy,2000.),
           np.where(seen,kin[:,2]*sign,0.),np.where(seen,close,3000.),
           skill==0,skill==10,meta[:,4],meta[:,5]),axis=1).astype(np.float32)


def eligible(x):
    return (x[:,0]>520.) & (x[:,0]<1950.) & (x[:,1]<420.) & (x[:,15]>455.)


def route(xp,tick,cars,kin,side,state,start=None):
    """Direct return on the current face. Use once, stop at approach or visible danger."""
    was=state[:,0]>0
    if tick==START:
        state[:,0]=start
        state[:,1]=xp.clip(cars[:,1],790.,1210.)
    depth=xp.where(side==0,cars[:,0],3000.-cars[:,0])
    close=(kin[:,0]>=0.) & (kin[:,4]<.75) & (abs(kin[:,0]-cars[:,0])<455.) & (abs(kin[:,1]-cars[:,1])<455.)
    active=(state[:,0]>0) & (depth>430.) & ~close & (tick<STOP)
    state[:,0]=active
    look=xp.clip(depth-260.,300.,2700.)
    return active,was & ~active,xp.where(side==0,look,3000.-look),state[:,1]
