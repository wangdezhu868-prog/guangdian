"""Controller shared by NumPy/ONNX and Torch. No simulator imports or opponent ID input."""
from strategy_v2.gain_plan import decide as gain_decide

PLANS=("gain","switch","react","read")
LABELS=("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
# Gate statistics: eligible opportunities, routed to read, to gain, changes,
# last expert, response-based overrides, kept draw, kept recall, response pivots,
# changes on response, number of fresh estimates, last mixture advantage.
LOG=12

def select(xp,profile,t,car,kin,side,state,style,reply,payoff,floor):
    """Prior trials' expected win difference across the reference behavior mixture.
    A gate changes choices at tactical boundaries only, not the drive command.
    """
    w=xp.where
    value=(style*payoff).sum(1)
    expected_gain=(value>=0.)
    ox=w(side==0,kin[:,0],3000.-kin[:,0])
    oy=kin[:,1]-1000.
    fresh=(kin[:,4]<.45)&(kin[:,0]>=0.)
    draw=(ox>=2080.)&(abs(oy)<580.)&((state[:,7]+1.)/(state[:,6]+2.)>=.4)
    recall=(ox<1640.)&((state[:,9]+1.)/(state[:,8]+2.)>=.4)
    eligible=fresh&((state[:,0]==0)|(state[:,0]==8))&(t<107.)&(draw|recall)
    # Paired response probabilities over 3 seconds: arm only minus base only.
    # Repeated base-vs-base positive events provide a simulation noise floor.
    delta_draw=reply[:,2,1,8]-reply[:,2,1,10]
    delta_recall=reply[:,3,1,9]-reply[:,3,1,11]
    support=w(draw,delta_draw>floor[0],delta_recall>floor[1])
    override=(profile==2)&eligible
    use_gain=w(override,~support,expected_gain)
    use_gain=w(profile==0,True,w(profile==3,False,use_gain))
    # The original executor enforces sensor freshness and occupied-skill locks.
    return profile*0+use_gain*1,value,override&(expected_gain!=use_gain)


def decide(xp,profile,t,ctx,now,future,car,kin,sums,side,state,adv,sd,mem,
           style,reply,payoff,floor,log):
    w=xp.where
    expert,value,override=select(xp,profile,t,car,kin,side,state,style,reply,payoff,floor)
    # Snapshot counters (no array views) before running in-place control.
    openings=mem[:,0]+0.
    pivots=mem[:,2]+0.
    changes=mem[:,3]+0.
    out=gain_decide(xp,expert,t,ctx,now,future,car,kin,sums,side,state,adv,sd,mem)
    event=mem[:,0]>openings
    pivot=mem[:,2]>pivots
    log[:,3]+=(event|pivot)&(log[:,0]+log[:,8]>0.)&(expert!=log[:,4])
    log[:,4]=w(event|pivot,expert,log[:,4])
    log[:,0]+=event
    log[:,1]+=event&(expert==0)
    log[:,2]+=event&(expert==1)
    log[:,5]+=event&override
    log[:,6]+=event&(mem[:,7]==2.)
    log[:,7]+=event&(mem[:,7]==3.)
    log[:,8]+=pivot
    log[:,9]+=mem[:,3]>changes
    log[:,10]+=(kin[:,4]<.45)&(kin[:,0]>=0.)
    log[:,11]=value
    return out
