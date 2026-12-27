"""G7 short options for a four-face holonomic car. Local inputs, mm; no simulator imports."""
import numpy as np
from strategy_v2.g5_option import observe,FEATURES as BASIC

FORK=34
RECORD=26
END=48
HISTORY=(26,30,34)
NAMES=("ppo","repeat","escape","relane")
FEATURES=(*BASIC,"signed_y","rival_signed_dy","rival_vy","rival_age","escape_dy","relane_dy","relane_seen","relane_dx")


def local(car,kin,tracks,side,previous,skill,meta):
    """Camera tracks, self pose and own executor only. Lane shifts are computed before the fork."""
    x=observe(car,kin,tracks,side,previous,skill,meta)
    seen=x[:,11]>.5
    y=car[:,1]
    away=np.where(seen&(abs(y-kin[:,1])>=12.),np.sign(y-kin[:,1]),np.where(y<=1000.,1.,-1.))
    escape=np.where((y+away*210.>1820.)|(y+away*210.<180.),-away,away)
    esc=np.clip(y+escape*210.,180.,1820.)-y
    dx=np.where(side[:,None]==0,1.,-1.)*(car[:,0,None]-tracks[:,:,0])
    dy=tracks[:,:,1]-y[:,None]
    own=(tracks[:,:,2]==side[:,None])&(tracks[:,:,4]>=0.)&(tracks[:,:,4]<.61)&(tracks[:,:,5]>=.60)
    safe=~seen[:,None]|(x[:,15,None]>500.)|(dy*escape[:,None]>0.)
    ok=own&(dx>110.)&(dx<800.)&(abs(dy)>=140.)&(abs(dy)<450.)&safe
    k=np.arange(len(x))
    best=np.where(ok,dx+abs(dy),1.e6).argmin(1)
    found=ok.any(1)
    goal=np.where(found,dy[k,best],escape*245.)
    lateral=np.clip(y+goal,180.,1820.)-y
    result=np.column_stack((x,y-1000.,np.where(seen,kin[:,1]-y,0.),np.where(seen,kin[:,3],0.),
            np.where(seen,kin[:,4],1.),esc,lateral,found,np.where(found,dx[k,best],1000.)))
    return result.astype(np.float32)


def allowed(x):
    return (x[:,0]>420.)&(x[:,0]<2580.)


def target(arm,tick,at_start,car,side):
    """Fixed option at one decision only. The project's anti-collision executor remains active."""
    if arm not in NAMES or tick<FORK:
        raise ValueError("Bad G7 action or time")
    elapsed=tick-FORK
    duration={"escape":2,"relane":8}.get(arm,0)
    eligible=allowed(at_start)&(duration>0)
    active=eligible&(elapsed<duration)
    release=eligible&(elapsed==duration)
    # Escape for 0.30s, or change lanes for 0.45s then follow the face for up to 0.75s.
    y=1000.+at_start[:,20]+at_start[:,24 if arm=="escape" else 25]
    if arm=="relane" and elapsed>=3:
        tx=np.clip(car[:,0]+np.where(side==0,-260.,260.),180.,2820.)
    else:
        tx=np.where(side==0,at_start[:,0],3000.-at_start[:,0])
    return active,release,tx.astype(np.float32),y.astype(np.float32)


def decision_input(frames):
    """The decision accepts only three local, pre-command frames, no branch telemetry."""
    frames=np.asarray(frames,np.float32)
    if frames.ndim!=3 or frames.shape[1:]!=(len(HISTORY),len(FEATURES)) or not np.isfinite(frames).all():
        raise ValueError("Need three finite G7 snapshots at 3.90, 4.50, 5.10 s")
    return frames.reshape(len(frames),-1)
