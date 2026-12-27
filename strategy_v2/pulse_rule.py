"""Frozen opportunity policies. All decisions from the local observation prefix only."""
import numpy as np
POLICIES=("hold","old","tree","joint","pulse","advance","rush","reaction")
def scores(out):
    joint=out[1]
    wait=joint.sum(-1)
    act=joint.sum(-2)
    score=lambda a:a[...,2]+.5*a[...,1]
    return score(wait).mean(1),score(act)-score(wait)

def choices(x,stage,fresh,out,tree=None):
    """78s estimates what would happen if we waited until 102s, not the early gain."""
    ready=(stage==8)&fresh
    w,delta=scores(out)
    lead=x[:,-1,12]-x[:,-1,13]
    old=ready&(lead<-.14)
    if x.shape[1]==131:
        behind=out[0][:,0]
        late_value=w+np.maximum(delta.max(1),0.)
        urgency=(w<.36)&(behind>.42)
        # If a late comeback is still forecast, leave the choice for 102.
        move=ready&urgency&(late_value<.48)
        return dict(advance=move.astype(int),rush=old.astype(int))
    if x.shape[1]!=171 or tree is None:raise ValueError("wrong decision window")
    conservative=delta-.35*out[-1]
    mix=.70*tree[:,:2]+.30*conservative
    def select(value,margin):
        return np.where(ready&(value.max(1)>margin),value.argmax(1)+1,0)
    pulse=select(mix,.0)
    # Relative probability of a return or of leaving the goal following probe
    # versus read. Direct clearing is considered within a small utility tie only.
    ox=x[:,-1,2]*3.
    draw=(ox>=2.080)&(abs(x[:,-1,3])<.58)
    response=out[4][np.arange(len(x)),0,1,draw.astype(int)]
    net=response[:,1]-response[:,2]
    strong=(response[:,1]>.08)&(net>.025)
    weak=(response[:,3]>.50)&(net<0.)
    close=abs(mix[:,0]-mix[:,1])<.035
    new=np.where(close&(pulse>0)&(mix[:,0]>0.)&strong,1,pulse)
    new=np.where(close&(pulse>0)&(mix[:,1]>0.)&weak,2,new)
    return dict(hold=np.zeros(len(x),int),old=old.astype(int),tree=select(tree[:,:2],0.),
           joint=select(conservative,0.),pulse=pulse,advance=pulse,rush=pulse,reaction=new)
