"""Current observations only. Same float32 threshold as feint_plan.step()."""
def need_release(state,now,kin):
    return ((state[:,0]==8)&(now[:,2]-now[:,3]<-.14)&
            (kin[:,0]>=0.)&(kin[:,4]>=0.)&(kin[:,4]<.45))
