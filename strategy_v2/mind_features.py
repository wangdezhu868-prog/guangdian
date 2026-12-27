"""Local features and finite policy interventions. Shared NumPy / CUDA code."""
ACTIONS = ("base","direct","draw","recall","deliver","cross")
DIRECTIONS = ("wait","home","attack","up","down")
HISTORY = 8
WIDTH = 32
HORIZONS = (8,20,32)


def features(xp,t,ctx,now,car,kin,sums,side,old,cmd):
    sign = xp.where(side==0,1.,-1.)
    x=(1500.+sign*(car[:,0]-1500.))/3000.
    y=(car[:,1]-1000.)/1000.
    ox=(1500.+sign*(kin[:,0]-1500.))/3000.
    oy=(kin[:,1]-1000.)/1000.
    fresh=(kin[:,4]<.45) & (kin[:,0]>=0.)
    scores=xp.clip(sums[:,:3]/20.,-2.,2.)
    local=xp.stack((x,y,ox,oy,sign*kin[:,2]/900.,kin[:,3]/900.,
                    fresh*1.,cmd[:,0]*sign/.65,cmd[:,1]/.65,old/10.,
                    now[:,0]/20.,now[:,1]/20.,now[:,2],now[:,3],now[:,4],now[:,5],
                    scores[:,0],scores[:,1],scores[:,2],ctx[:,108],
                    x*0.+t/120.,x-ox,y-oy,abs(oy)),1)
    routes=xp.clip(ctx[:,34:58].reshape(-1,4,6)[:,:,:2].reshape(-1,8),-2.,2.)
    z=xp.concatenate((local,routes),1)
    if hasattr(z,"to"):
        return z.to(dtype=xp.float32)
    return z.astype(xp.float32,copy=False)


def prime(xp,action,t,car,kin,side,state):
    """Enter a plan before calling the existing feedback executor.

    Base continues the BR2 / bank controls without new tactical interventions
    for the forecast window. No privileged target or simulator score is read.
    """
    w=xp.where
    other=w(side==0,kin[:,0],3000.-kin[:,0])
    dy=kin[:,1]-1000.
    flank=w(abs(dy)>120.,w(dy>0.,-1.,1.),w(car[:,1]>1000.,1.,-1.))
    active=action>=0
    phase=w(action==0,w(state[:,15]>0,8,0),w(action==1,5,w(action==2,1,
            w(action==3,3,w(action==4,6,4)))))
    state[:,0]=w(active,phase,state[:,0])
    state[:,1]=w(active,t,state[:,1])
    state[:,2]=w(active,flank,state[:,2])
    state[:,3]=w(active,other,state[:,3])
    state[:,4]=w(active,dy,state[:,4])
    state[:,5]=w(active,t+4.8,state[:,5])
    state[:,6]+=action==2
    state[:,8]+=action==3
    state[:,10]+=action>0
    state[:,11]+=action==5
    state[:,12]+=action==4
    state[:,13]=w((action>0)&(state[:,13]==0.),t,state[:,13])
    state[:,15]=w(action>0,0.,state[:,15])
