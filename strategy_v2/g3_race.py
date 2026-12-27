"""Gold-only lane opening. Shared NumPy/PyTorch pure-pursuit waypoints for V2.

Uses the lookahead-circle idea of regulated pure pursuit, reusing the legacy
controller's live opponent-avoidance and velocity envelope. The lateral entry
and disk-alignment gates are contest adaptations for fixed-yaw holonomic cars.
https://arxiv.org/abs/2305.20026
https://github.com/ros-navigation/navigation2/tree/main/nav2_regulated_pure_pursuit_controller
"""
WIDTH=5


def lane(xp, t, car, kin, tracks, side, state):
    """The only inputs are live camera observations, local tracks and memory.

    State [N,5] columns: phase, entry depth, lane, successful starts, timeouts.
    Returns active and released masks plus a temporary waypoint in world mm.
    """
    w=xp.where
    phase=state[:,0]
    red=side==0
    mx=w(red,car[:,0],3000.-car[:,0])
    my=w(red,car[:,1],2000.-car[:,1])
    x=w(red[:,None],tracks[:,:,0],3000.-tracks[:,:,0])
    y=w(red[:,None],tracks[:,:,1],2000.-tracks[:,:,1])
    # A strip is only offered after a fresh, color-identified own piece.
    valid=(tracks[:,:,4]>=0.) & (tracks[:,:,4]<1.) & (tracks[:,:,5]>=.65)
    legal=valid & (tracks[:,:,2]==side[:,None]) & (x>=1120.) & (x<1690.) & (y>1060.) & (y<1290.)
    ix=w(legal,x,9999.).argmin(1)
    row=xp.arange(len(ix),device=car.device) if hasattr(car,"is_cuda") else xp.arange(len(ix))
    # At most one attempt, never re-launch after collision avoidance or timeout.
    attempt=(phase==0.) & (t<.91) & (mx<930.) & (my>1270.) & legal.any(1)
    entry=w(attempt,x[row,ix]+335.,state[:,1])
    target=w(attempt,xp.clip(y[row,ix],1110.,1175.),state[:,2])
    p=w(attempt,1.,phase)
    # Project the lookahead circle on the next axis-aligned segment.
    # The 182 mm radius gives ~0.28 s at nominal 650 mm/s.
    radius=182.
    d2=(entry-mx)**2+(1495.-my)**2
    p=w((p==1.) & ((d2<radius*radius) | (mx>=entry-48.)),2.,p)
    p=w((p==2.) & (my<=target+radius) & (mx>=entry-130.),3.,p)
    toward=xp.sqrt(xp.clip(radius*radius-(mx-entry)**2,0.,radius*radius))
    home=xp.sqrt(xp.clip(radius*radius-(my-target)**2,0.,radius*radius))
    # If drift takes us off the nominal axis, rejoin before advancing.
    tx=w(p==3.,xp.clip(mx-home,325.,2700.),entry)
    ty=w(p==1.,1495.,w(p==2.,xp.maximum(my-toward,target),target))
    seen=(kin[:,0]>=0.) & (kin[:,4]<.60)
    # A conservative clearance test, on top of the executor's segment check.
    close=seen & (abs(kin[:,0]-car[:,0])<535.) & (abs(kin[:,1]-car[:,1])<535.)
    finished=(p==3.) & (mx<430.)
    abort=close | finished | (t>=7.8)
    p=w(((p>0.) & (p<4.) & abort) | ((p==0.) & (t>.91)),4.,p)
    active=(p>0.) & (p<4.)
    released=(phase>0.) & (phase<4.) & ~active
    state[:,1]=entry
    state[:,2]=target
    state[:,3]+=attempt & active
    state[:,4]+=released & (t>=7.8)
    state[:,0]=p
    return active,released,w(red,tx,3000.-tx),w(red,ty,2000.-ty)


def install(policy):
    """Attach to an existing PhaseLivePolicy. Reset on each sprint's first tick."""
    import numpy as np
    bot=policy.sprint
    state=np.zeros((1,WIDTH),np.float32)
    def act(car,summary,post,kin,t,chosen,switch):
        if bot.tick_count==0:
            state.fill(0.)
        if t>8.1:
            return chosen,switch
        active,released,x,y=lane(np,t,car[None],kin[None],bot.belief.tracks[None],
                                 np.asarray([bot.side]),state)
        b=bot.skills
        if released[0]:
            b.exec_skill=-1
            b.exec_phase=6
            b.exec_meta[:]=0.
        if active[0]:
            b.best_aff[10,0]=1.
            b.best_aff[10,4]=1.5
            b.best_route[10,:,0]=x[0]
            b.best_route[10,:,1]=y[0]
            b.best_pphase[10]=3 if state[0,0]==3 else 5
            return 10,True
        return chosen,switch
    bot.action_filter=act
    return state
