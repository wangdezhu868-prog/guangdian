"""One active inspection per match. Shared control for the isolated follow-up trial."""


def inspection(xp,used,action,t,ctx,state,car,kin,sums,prev,age,side):
    depth=xp.where(side==0,car[:,0],3000.-car[:,0])
    ox=xp.where(side==0,kin[:,0],3000.-kin[:,0])
    safe=(kin[:,0]>=0.) & (kin[:,4]<.45) & (ox>1650.) & (state[:,4]>.48)
    uncertain=(state[:,0]-sums[:,0]>1.6) | (abs(state[:,0]-state[:,1])<2.)
    inspecting=prev==3
    # Initiate only while parked, before abandoning a visually ambiguous goal.
    start=(~used) & (prev==1) & (age>=1.2) & (depth<520.) & safe & (t<114.) & (
          (action==4) | ((age>=4.) & uncertain) | (action==3))
    reached=(depth>=755.) & (depth<=925.) & (abs(car[:,1]-1000.)<140.)
    # Record a fresh forecast made at the new viewpoint before changing plans.
    observed=(ctx[:,10]>=.25)&(ctx[:,10]<=.31)&(abs(ctx[:,11])<.14)&(ctx[:,147]>.5)
    done=reached & observed & (age>=.60)
    cancel=(~safe) | (age>=2.4) | (t>=116.)
    # Interrupt if the opponent is approaching. When information is ambiguous
    # return home, reserving raids for evidence of a deficit.
    behind=(state[:,3]-state[:,2]>.15) & (state[:,1]>sums[:,0]+1.)
    finish=xp.where(done & behind & safe & (t<113.),4,2)
    base=xp.where(action==3,xp.where(depth<500.,1,2),action)
    result=xp.where(start,3,base)
    result=xp.where(inspecting,xp.where(done | cancel,finish,3),result)
    return xp.where(kin[:,4]>=.45,1,result),used | start,done & inspecting
