"""Receding selection among feedback plans, shared with on-vehicle inference.

The DFP leaf weights are inherited from flow_plan. Margins/control gates are
competition design constants, not learned causal guarantees. Do not reward
change itself: an already open lane can still be exploited.
"""
from strategy_v2.feint_plan import step
from strategy_v2.mind_features import prime

PROFILES=("read","gate","value","cover")
MEMORY=12


def _copy(a):
    return a.clone() if hasattr(a,"clone") else a.copy()


def _take(xp,a,i):
    return xp.where(i==0,a[:,0],xp.where(i==1,a[:,1],xp.where(i==2,a[:,2],
           xp.where(i==3,a[:,3],xp.where(i==4,a[:,4],a[:,5])))))


def rank(xp,t,pred,sd,car,kin,side,ctx):
    """score predicted lead, net score change, exposure. One row per option."""
    w=xp.where
    depth=w(side==0,car[:,0],3000.-car[:,0])
    ox=w(side==0,kin[:,0],3000.-kin[:,0])
    oy=abs(kin[:,1]-1000.)
    # 1.2, 3.0 and 4.8 s. Branches are full feedback options, not
    # counterfactual predictions from the old six-action Flow encoder.
    weights=(.12,.30,.58) if t<115.2 else ((.25,.75,0.) if t<117. else (1.,0.,0.))
    u=.58*(2.*pred[...,9]-1.)+.36*pred[...,10]-.44*pred[...,8]
    spread=1.16*sd[...,9]+.36*sd[...,10]+.44*sd[...,8]
    utility=sum((u[:,:,j]-.5*spread[:,:,j])*a for j,a in enumerate(weights))
    reach=t+(2500.-depth)/580.+1.5<120.
    strip=((ctx[:,34:52:6]>.5)&(ctx[:,35:53:6]>0.)&(10.*ctx[:,38:56:6]<120.-t)).any(1)
    can_foil=(depth>=1150.)&((ox<2210.)|(oy>340.))
    show=(ox>=2080.)&(oy<580.)&reach&(t<107.)
    recall=(ox<1640.)&reach&(t<107.)
    feasible=xp.stack((depth>=0.,reach,show,recall,strip,can_foil&reach),1)
    return w(feasible,utility,-1.e3)


def decide(xp,profile,t,ctx,now,future,car,kin,sums,side,state,pred,sd,mem):
    """Read state is mutable. mem persists for a round and is telemetry only."""
    w=xp.where
    code=profile*0+4
    trial=_copy(state)
    old_stage=_copy(state[:,0])
    mode,flank=step(xp,code,t,ctx,now,future,car,kin,sums,side,trial)
    opening=(trial[:,10]>state[:,10]) & (kin[:,4]<.45)
    original=w(trial[:,0]==1,2,w(trial[:,0]==3,3,1))
    feint=(original==2)|(original==3)
    # Once a response is actually seen, test a second decision at the
    # handoff. Never convert a prediction alone to an observed response.
    pivot=(trial[:,11]>state[:,11])|((old_stage==3)&(trial[:,0]==6))
    pivot=pivot & (kin[:,4]<.45) & (ctx[:,108]<.5)
    u=rank(xp,t,pred,sd,car,kin,side,ctx)
    direct=u[:,1]
    best=u.argmax(1)
    original_score=_take(xp,u,original)
    # A natural return and a forced return carry different diagnostic labels.
    # Compare the action against *both* no tactical change and direct attack.
    leave=pred[:,:,2,12]
    back=pred[:,:,2,11]
    probs=w((original==2)[:,None],leave,back)
    diffs=w((original==2)[:,None],sd[:,:,2,12],sd[:,:,2,11])
    inc=_take(xp,probs,original)-w(probs[:,0]>probs[:,1],probs[:,0],probs[:,1])
    evidence=inc>_take(xp,diffs,original)
    # "gate" only reroutes a futile feint to a better direct assault.
    gate=feint & ~evidence & (direct>original_score)
    # "value" additionally compares staying on BR2 and a home delivery.
    value=(_take(xp,u,best)>original_score+.025)
    # "cover" asks for lower predicted contact exposure before taking a risk.
    base_risk=_take(xp,pred[:,:,2,8],original)
    safer=base_risk-pred[:,0,2,8]>.12
    stop_risk=safer & (u[:,0]>original_score-.045)
    choice=w((profile==1)&gate,1,w((profile==2)&value,best,w((profile==3)&stop_risk,0,original)))
    replace=opening & (choice!=original) & (profile>0)
    # At a live switch the two viable routes are a delivery vs an opposite-side
    # attack. Otherwise preserve the actual observed reply and existing skill.
    reply=w(trial[:,0]==4,5,4)
    alt=w(reply==5,4,5)
    replan=pivot & (profile==2) & (_take(xp,u,alt)>_take(xp,u,reply)+.07) & (_take(xp,u,alt)>-999.)
    chosen=w(replace,choice,w(replan,alt,-1))
    # A continuation must retain the original trial's read of the rival and
    # the consumed option budget. Only the physical continuation is redirected.
    trial[:,0]=w(replan,w(alt==5,4.,6.),trial[:,0])
    trial[:,11]+=1.*(replan & (alt==5))-1.*(replan & (reply==5))
    trial[:,12]+=1.*(replan & (alt==4))-1.*(replan & (reply==4))
    dy=kin[:,1]-1000.
    updated=w(abs(dy)>120.,w(dy>0.,-1.,1.),w(car[:,1]>1000.,1.,-1.))
    trial[:,2]=w(replan,updated,trial[:,2])
    mode=w(replan,w(alt==5,8,5),mode)
    flank=w(replan & (alt==5),-trial[:,2],flank)
    # Execute the exact roll-in used to train the new branch predictions.
    amended=_copy(state)
    prime(xp,w(replace,choice,-1),t,car,kin,side,amended)
    new_mode,new_flank=step(xp,code,t,ctx,now,future,car,kin,sums,side,amended)
    mode=w(replace,new_mode,mode)
    flank=w(replace,new_flank,flank)
    state[:]=w(replace[:,None],amended,trial)
    mem[:,0]+=opening
    mem[:,1]+=replace
    mem[:,2]+=pivot
    mem[:,3]+=replan
    mem[:,4]+=opening & feint
    mem[:,5]+=opening & feint & evidence
    mem[:,6]=w(opening,original,mem[:,6])
    mem[:,7]=w(opening,choice,mem[:,7])
    mem[:,8]=w(opening,t,mem[:,8])
    mem[:,9]=w(opening,inc,mem[:,9])
    mem[:,10]=w(opening,_take(xp,pred[:,:,2,7],original),mem[:,10])
    mem[:,11]+=replace & (choice==0)
    return mode,flank,u,chosen
