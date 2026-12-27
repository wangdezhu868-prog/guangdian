"""Single 4.20 s gold_spoil gate. Strictly pre-action, pure NumPy."""
import numpy as np
from strategy_v2.g10_inputs import encode,vision
from strategy_v2.g11_policy import Sensors,predict,read_model,pick,OUT as VISION

FORK=28
SKILL=11
SIGNALS=("known","warn","geometry","both","feasible","fresh","request")

def camera_signals(local,tr,s):
    """Only same-tick camera tracks and motion estimates. Distances are field mm."""
    x=np.asarray(local)
    side=np.asarray(s)
    fresh=(tr[:,:,4]>=0)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.6)
    depth=np.where(side[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    near=[]
    for team,center in ((side,200.),(1-side,2800.)):
        ok=fresh&(tr[:,:,2]==team[:,None])
        dx=np.maximum(np.abs(depth-center)-166.5,0.)
        dy=np.maximum(np.abs(tr[:,:,1]-1000.)-266.5,0.)
        near.append(np.where(ok,np.hypot(dx,dy),np.inf).min(1))
    valid=np.isfinite(near[0])&np.isfinite(near[1])
    warn=valid&(near[1]+100.<near[0])
    # A partial check of skills.py:542, in coordinates oriented toward our own goal at x=200.
    # Stricter camera freshness and hard color. No posterior lanes, ETA or collision checks here.
    seen=x[:,11]>.5
    ex=x[:,0]-x[:,12]
    ey=1000.+x[:,20]+x[:,21]
    pred_x=np.clip(ex+1.5*x[:,14],150.,2850.)
    pred_y=np.clip(ey+1.5*x[:,22],150.,1850.)
    opp=fresh&(tr[:,:,2]==(1-side)[:,None])
    lane=(tr[:,:,1]>=680.)&(tr[:,:,1]<=1320.)
    aligned=np.hypot(depth-pred_x[:,None],tr[:,:,1]-pred_y[:,None])<=480.
    hint=seen&(np.hypot(ex-2800.,ey-1000.)<=1550.)&(opp&lane&aligned).any(1)
    return dict(known=valid,warn=warn,geometry=hint,both=warn&hint)



def gate(t,local,tr,side,active,proposal):
    """proposal columns: skill11 affordance, mask11, executing id, PPO proposed id, switch bit."""
    n=len(local)
    if t!=FORK or np.shape(local)!=(n,28) or np.shape(tr)!=(n,32,6) or np.shape(side)!=(n,):
        raise ValueError("Only pre-action at tick 28 is accepted")
    p=np.asarray(proposal)
    if p.shape!=(n,5) or np.shape(active)!=(n,) or not all(np.isfinite(v).all() for v in (local,tr,p)):
        raise ValueError("Malformed camera or executor data")
    if not all(np.isin(v,[0,1]).all() for v in (active,side,p[:,[0,1,4]])):
        raise ValueError("Invalid masks")
    out=camera_signals(local,tr,side)
    out["feasible"]=(p[:,0]>.5)&(p[:,1]>.5)
    # A completed route may commit the proposed skill even with switch bit zero.
    out["fresh"]=(p[:,2]!=SKILL)&(p[:,3]!=SKILL)
    live=np.asarray(active,bool)
    out["request"]=out["both"]&out["feasible"]&out["fresh"]
    return np.column_stack([out[k]&live for k in SIGNALS])


class VisionPrefix:
    """Optional secondary condition only. Reproduce G11 visual early or late without G12 gap veto."""
    def __init__(self):
        self.sensors=Sensors()
        self.models={t:read_model(VISION/f"vision_{t}.npz") for t in (20,24)}

    def advise(self,t,local,tr,cmd,side,st,active,prior):
        # Six frame positions yield five G10 observations, with commands ending at t-1.
        n=len(side)
        if (t not in (20,24) or local.shape!=(n,6,28) or tr.shape!=(n,6,32,6) or cmd.shape!=(n,5,2)
                or st.shape!=(n,6) or active.shape!=(n,) or prior.shape!=(n,)):
            raise ValueError("Prefix input timing")
        previous=vision(local[:,0],tr[:,0],side)
        rows=[]
        for j in range(1,6):
            current=vision(local[:,j],tr[:,j],side)
            rows.append(encode(t-5+j,previous,current,tr[:,j],side,cmd[:,j-1]))
            previous=current
        hist=np.stack(rows,1)
        x,allowed,held,fast,_=self.sensors.describe(hist,tr[:,-1],st,side,None,"vision")
        adv=predict(x,self.models[t])[:,0]
        change=pick(adv,allowed,held)&active.astype(bool)&~prior.astype(bool)
        return change,fast,adv
