"""Relative 4.8 s outcome planning at decision points, shared CPU / CUDA."""
from strategy_v2.feint_plan import step
from strategy_v2.mind_features import prime
from strategy_v2.mind_plan import _copy, _take

NAMES=("read","gain","strike","repeat")
MEMORY=12


def rank(xp,t,ctx,car,kin,side,state,adv,spread):
    w=xp.where
    depth=w(side==0,car[:,0],3000.-car[:,0])
    ox=w(side==0,kin[:,0],3000.-kin[:,0])
    off=abs(kin[:,1]-1000.)
    reach=t+(2500.-depth)/580.+1.5<120.
    strip=((ctx[:,34:52:6]>.5)&(ctx[:,35:53:6]>0.)&(10.*ctx[:,38:56:6]<120.-t)).any(1)
    cross=(depth>=1150.)&((ox<2210.)|(off>340.))
    draw=(ox>=2080.)&(off<580.)&reach&(t<107.)&((state[:,7]+1.)/(state[:,6]+2.)>=.4)
    recall=(ox<1640.)&reach&(t<107.)&((state[:,9]+1.)/(state[:,8]+2.)>=.4)
    feasible=xp.stack((depth>=0.,reach,draw,recall,strip,cross&reach),1)
    u=adv[:,:,2,0]-spread[:,:,2,0]-.5*adv[:,:,2,2]
    return w(feasible,u,-1.e3)


def decide(xp,profile,t,ctx,now,future,car,kin,sums,side,state,adv,sd,mem):
    """read and repeat are identical controls. No telemetry is fed back."""
    w=xp.where
    code=profile*0+4
    test=_copy(state)
    mode,wing=step(xp,code,t,ctx,now,future,car,kin,sums,side,test)
    fresh=(kin[:,4]<.45)&(kin[:,0]>=0.)
    original=w(test[:,0]==1,2,w(test[:,0]==3,3,1))
    opening=(test[:,10]>state[:,10]) & fresh
    pivot=((test[:,11]>state[:,11])|((state[:,0]==3)&(test[:,0]==6))) & fresh & (ctx[:,108]<.5)
    scores=rank(xp,t,ctx,car,kin,side,state,adv,sd)
    best=scores.argmax(1)
    improve=_take(xp,scores,best)-_take(xp,scores,original)
    enabled=(profile==1)|(profile==2)
    # At the boundary only. Never interrupt a push when changing intent.
    revise=opening & enabled & (improve>.025) & (best!=original)
    # An opportunistic early start is permitted only on top of the free skill,
    # outside the danger area and without bypassing a locked home defence.
    ox=w(side==0,kin[:,0],3000.-kin[:,0])
    danger=(ox<920.)&(abs(kin[:,1]-1000.)<540.)
    free=(state[:,0]==0)&(test[:,0]==0)&(state[:,10]<2)&(t>=state[:,5])&(ctx[:,108]<.5)
    extra=(profile==2)&free&fresh&~danger&(t>=7.8)&(t<106.)&(now[:,2]-now[:,3]<.24)
    extra=extra & (best!=0) & (_take(xp,scores,best)>scores[:,0]+.05)
    redirect=revise|extra
    # Compare the two continuations *after* an observed response. A base
    # forecast is not permission to fabricate a successful lure.
    reply=w(test[:,0]==4,5,4)
    alternative=w(reply==5,4,5)
    replan=pivot&enabled&(_take(xp,scores,alternative)>-999.)&(
        _take(xp,scores,alternative)>_take(xp,scores,reply)+.025)
    test[:,0]=w(replan,w(alternative==5,4.,6.),test[:,0])
    test[:,11]+=1.*(replan&(alternative==5))-1.*(replan&(reply==5))
    test[:,12]+=1.*(replan&(alternative==4))-1.*(replan&(reply==4))
    dy=kin[:,1]-1000.
    flank=w(abs(dy)>120.,w(dy>0.,-1.,1.),w(car[:,1]>1000.,1.,-1.))
    test[:,2]=w(replan,flank,test[:,2])
    mode=w(replan,w(alternative==5,8,5),mode)
    wing=w(replan,w(alternative==5,-flank,flank),wing)
    alt=_copy(state)
    prime(xp,w(redirect,best,-1),t,car,kin,side,alt)
    m,f=step(xp,code,t,ctx,now,future,car,kin,sums,side,alt)
    state[:]=w(redirect[:,None],alt,test)
    chosen=w(redirect,best,w(replan,alternative,-1))
    mem[:,0]+=opening
    mem[:,1]+=revise
    mem[:,2]+=pivot
    mem[:,3]+=replan
    mem[:,4]+=extra
    mem[:,5]+=redirect&(best==0)
    mem[:,6]=w(opening|extra,w(extra,0,original),mem[:,6])
    mem[:,7]=w(opening|extra,w(redirect,best,original),mem[:,7])
    mem[:,8]=w(opening|extra,t,mem[:,8])
    mem[:,9]=w(opening,improve,mem[:,9])
    mem[:,10]+=redirect&((best==2)|(best==3))
    mem[:,11]+=redirect&(best==4)
    return w(redirect,m,mode),w(redirect,f,wing),scores,chosen
