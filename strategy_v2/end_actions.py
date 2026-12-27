"""Two decision times. Reuse existing feedback options and lidar/vision inputs."""
from strategy_v2.mind_features import prime
from strategy_v2.feint_plan import step

TIMES=(680,740)
OPTIONS=(("read","probe","raid"),("continue","raid","deliver"))

def select(xp,j,act,car,kin,side):
    # Invalid measurements cannot release the current policy.
    w=xp.where
    fresh=(kin[:,0]>=0.)&(kin[:,4]>=0.)&(kin[:,4]<.45)
    ox=w(side==0,kin[:,0],3000.-kin[:,0])
    draw=(ox>=2080.)&(abs(kin[:,1]-1000.)<580.)
    probe=w(draw,2,w(ox<1640.,3,1))
    value=w(act==1,probe,1) if j==0 else w(act==1,1,4)
    return w(fresh&(act>0)&(act<=2),value,-1)

def intervene(xp,j,act,code,t,ctx,now,future,car,kin,sums,side,state):
    option=select(xp,j,act,car,kin,side)
    prime(xp,option,t,car,kin,side,state)
    mode,wing=step(xp,code,t,ctx,now,future,car,kin,sums,side,state)
    return mode,wing,option

def vector(xp,hist,ctx,state,prev):
    # Local observations and own recent tactical state only. Append the preceding
    # decision epoch, not its future outcome or an opponent policy identifier.
    phase=xp.stack(tuple(state[:,0]==k for k in range(10)),1)
    choice=xp.stack(tuple(prev==k for k in range(3)),1)
    x=xp.concatenate((hist.reshape(len(hist),-1),ctx,phase,choice,
                      xp.clip(state[:,6:13]/4.,0.,2.),state[:,15:16]),1)
    return x.float() if hasattr(x,"float") else x.astype(xp.float32)
