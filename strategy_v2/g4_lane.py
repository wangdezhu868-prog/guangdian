"""State-dependent termination and short, measured follow-throughs for the G3 lane option.

Adapted from Nav2's SimpleProgressChecker (distance within a time window)
and Regulated Pure Pursuit (G3). The option termination conditions are
explicit candidates, not a trained Option-Critic agent.
"""
from strategy_v2.g3_race import lane

WIDTH=10
NAMES=("ppo","lane","entry","push45","push90","push150","cap450","cap540",
       "progress","visible","align","short_align")


def step(xp,t,car,kin,tracks,side,state,code):
    """Call once every 150 ms. No score or true state is passed.

    First 5 columns are G3 state. 5 tracks push ticks, 6 and 7 keep
    progress reference and age, 8 counts unseen ticks, 9 marks early exit.
    """
    w=xp.where
    active,released,x,y=lane(xp,t,car,kin,tracks,side,state[:,:5])
    push=active & (state[:,0]==3.)
    red=side==0
    mx=w(red,car[:,0],3000.-car[:,0])
    age=state[:,5]
    reset=(age==0.) | (state[:,6]-mx>=80.)
    state[:,6]=w(push & reset,mx,state[:,6])
    state[:,7]=w(push & ~reset,state[:,7]+1.,0.)
    # Newly observed own disks inside the front part of our swept strip.
    ahead=w(red[:,None],-1.,1.)*(tracks[:,:,0]-car[:,0,None])
    offset=tracks[:,:,1]-car[:,1,None]
    ok=((tracks[:,:,4]>=0.) & (tracks[:,:,4]<.46) & (tracks[:,:,5]>=.65)
        & (tracks[:,:,2]==side[:,None]) & (ahead>105.) & (ahead<515.) & (abs(offset)<190.))
    seen=ok.any(1)
    state[:,8]=w(push & ~seen,state[:,8]+1.,0.)
    # Align to the group's mean, never steer more than 45 mm off the lane.
    center=car[:,1]+w(ok,offset,0.).sum(1)/xp.clip(ok.sum(1),1,32)
    align=push & seen & ((code==10)|(code==11))
    y=w(align,y+xp.clip(center-y,-45.,45.),y)
    stalled=state[:,7]>=4.
    lost=(state[:,8]>=3.) & (age>=3.) & (mx>=660.)
    abort=push & ((code==2) | ((code==3)&(age>=3.)) | ((code==4)&(age>=6.))
                  | ((code==5)&(age>=10.)) | ((code==8)&stalled)
                  | ((code==9)&(lost|stalled)) | ((code==11)&(lost|stalled|(age>=8.))))
    abort=abort | (active & (((code==6)&(t>=4.5)) | ((code==7)&(t>=5.4-1e-6))))
    state[:,9]=w(abort,1.,state[:,9])
    state[:,5]+=push & ~abort
    state[:,0]=w(abort,4.,state[:,0])
    return active & ~abort & (code>0), (released|abort) & (code>0),x,y


def install(policy,name):
    """Explicitly opt into one experimental opening on a PhaseLivePolicy."""
    import numpy as np
    code=np.array([NAMES.index(name)])
    bot=policy.sprint
    state=np.zeros((1,WIDTH),np.float32)
    def act(car,summary,post,kin,t,chosen,switch):
        if bot.tick_count==0:
            state.fill(0.)
        if t>8.1:
            return chosen,switch
        active,released,x,y=step(np,t,car[None],kin[None],bot.belief.tracks[None],
                                  np.asarray([bot.side]),state,code)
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
