"""Holonomic sampled velocities and discrete lane scoring. NumPy / torch, metres.
See Fox/Burgard/Thrun, PythonRobotics DWA and Chai et al. MultiPath.
This finite velocity set has no experimentally certified stopping envelope.
"""

def fresh(k):
    return (k[:,0]>=0.)&(k[:,4]>=0.)&(k[:,4]<.45)

def pos(xp,xy,side):
    return xp.stack((xp.where(side==0,xy[:,0],3000.-xy[:,0])*.001,xy[:,1]*.001-1.),1)

def update(xp,w,path,observed):
    # 160mm bandwidth, retaining the original prior if the observation is unlikely.
    err=((path[:,:,0]-observed[:,None])**2).sum(-1)
    q=w*xp.exp(-err/(2.*.16**2))
    z=q.sum(1,keepdims=True)
    return xp.where(z>.015,q/xp.clip(z,1.e-8,2.),w)

def side_values(xp,me,w,paths,late):
    """Compare 2 straight, open-loop approaches to the existing 2200/+-460 waypoints.
    Look only at the remaining endpoint when the 1.20s reading is available.
    """
    vals=[]
    for sign in (-1.,1.):
        dx=2.2-me[:,0];dy=sign*.46-me[:,1]
        dist=xp.sqrt(dx*dx+dy*dy+.0001)
        score=dist*.22
        for j,time in ([(1,1.8)] if late else [(0,1.2),(1,3.)]):
            f=xp.clip(.65*time/dist,0.,1.)
            ex=me[:,0]+f*dx
            ey=me[:,1]+f*dy
            gap=xp.maximum(abs(ex[:,None]-paths[:,:,j,0]),abs(ey[:,None]-paths[:,:,j,1]))
            cost=xp.clip((.54-gap)/.22,0.,1.)
            score=score+(cost*w).sum(1)
        vals.append(score)
    return xp.stack(vals,1)

def change_flank(xp,car,kin,side,current,weight,paths,late):
    if late:weight=update(xp,weight,paths,pos(xp,kin,side))
    values=side_values(xp,pos(xp,car,side),weight,paths,late)
    adv=(values[:,1]-values[:,0])*current
    return xp.where((adv>(.25 if late else .11))&fresh(kin),-current,current),adv,weight

def steer(xp,me,tracker,requested):
    """Evaluate original, reduced, tangent and stopped velocities against a moving box.
    The native skill already plans its long route and enforces velocity limits.
    The wrapper only modifies nonzero commands with fresh data, never increases speed.
    """
    p=me[:,:2]*.001
    r=tracker[:,:2]*.001
    v=xp.clip(tracker[:,2:4]*.001,-.90,.90)
    rel=r-p
    length=xp.sqrt((rel**2).sum(1,keepdims=True)+1.e-10)
    normal=rel/length
    tangent=xp.stack((-normal[:,1],normal[:,0]),1)
    mag=xp.sqrt((requested**2).sum(1,keepdims=True))
    radial=(normal*requested).sum(1,keepdims=True)
    slide=requested-xp.clip(radial,0.,10.)*normal
    zero=requested*0.
    alt=xp.stack((requested,requested*.55,requested*.20,slide,tangent*.75*mag,-tangent*.75*mag,zero),1)
    # A clipped field boundary must not make an infeasible route attractive.
    score=((alt-requested[:,None])**2).sum(-1)
    close=score*0.
    for dt in (.15,.30,.45):
        q=r+dt*v
        q=xp.stack((xp.clip(q[:,0],.147,2.853),xp.clip(q[:,1],.147,1.853)),1)
        pred=p[:,None]+alt*dt
        gap=q[:,None]-pred
        sep=xp.maximum(abs(gap[:,:,0]),abs(gap[:,:,1]))
        cost=xp.clip((.365-sep)/.095,0.,1.)
        close=xp.maximum(close,cost)
        collision=(q[:,None]-p[:,None])
        forward=(alt*collision).sum(-1)/xp.sqrt((collision**2).sum(-1)+1.e-8)
        score=score+cost*(.36+2.*xp.clip(forward,0.,1.))
        wall=(pred[:,:,0]<.145)|(pred[:,:,0]>2.855)|(pred[:,:,1]<.145)|(pred[:,:,1]>1.855)
        score=score+wall*1.0
    # A moving opponent can cross an already occupied stopping point. In that
    # case prefer braking if the marginal alternative still drives into them.
    best=score.argmin(1)
    accept=fresh(tracker)&(mag[:,0]>.0001)&(close[:,0]>0.)&(radial[:,0]>0.)
    idx=xp.where(accept,best,0)
    chosen=alt[:,0]
    for j in range(1,7):chosen=xp.where((idx==j)[:,None],alt[:,j],chosen)
    return chosen,idx
