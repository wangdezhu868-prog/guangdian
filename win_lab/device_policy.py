"""CUDA-only whole-strip planning from local tracks, in mm. No referee or world state input.

The four-face sweep geometry follows policy_lab/controller.py and win_lab/tactics.py.
Threat interception, access to the back of a wall-bound piece and regulation/golden
objectives are described with their original sources in win_lab/文献与规则.md.
"""
import warp as wp
from win_lab.device_mixtures import MIX_NAMES, choose_expert


POLICY_NAMES=("direct","poach","intercept","sweep","scatter","stage","guard","raid",
              "adaptive_balanced","adaptive_press","adaptive_guard","adaptive_boundary",
              "adaptive_clock","adaptive_cautious","adaptive_burst","adaptive_denial",
              "adaptive_scout","adaptive_value","adaptive_recover","adaptive_mix")+MIX_NAMES
POLICY_ID={name:i for i,name in enumerate(POLICY_NAMES)}
FEATURES=("score","clear","advance","intercept","freeze","spread","protect","travel",
          "contest","scout","chase","preserve")
ACTIONS=("return","align","clear","intercept","freeze","scatter","stage","guard",
         "scout","search","yield","hold")
ACTION_NAMES=ACTIONS
CANDIDATES=7*64+7
BAD=-1.e7


@wp.func
def _in_goal(p:wp.vec2,t:int):
    left=float(t)*2600.
    return (p[0]>left+33.5 and p[0]<left+366.5 and p[1]>733.5 and p[1]<1266.5)


@wp.func
def _dist_goal(p:wp.vec2,t:int):
    left=float(t)*2600.
    return wp.length(wp.vec2(wp.max(0.,wp.max(left+40.-p[0],p[0]-left-360.)),
                             wp.max(0.,wp.max(740.-p[1],p[1]-1260.))))


@wp.func
def _own_value(label:float, value:float, team:int):
    nominal=wp.where(value>0.,value,2.8125)
    return nominal*wp.where(label<0.,.5,wp.where(int(label)==team,1.,0.))


@wp.func
def _axis(u:float,v:float,axis:int):
    if axis==0:
        return wp.vec2(u,v)
    return wp.vec2(v,u)


@wp.func
def _blocked(a:wp.vec2,b:wp.vec2,enemy:wp.vec2,pad:float):
    # Continuous segment against the expanded opposing car. An existing overlap
    # is allowed to separate without crossing through its center.
    if enemy[0]<0.:
        return False
    off=a-enemy
    step=b-a
    if wp.abs(off[0])<pad and wp.abs(off[1])<pad and wp.dot(step,off)>=0. and wp.length(b-enemy)>wp.length(off)+1.:
        return False
    near=float(0.)
    far=float(1.)
    for k in range(2):
        if wp.abs(step[k])<.001:
            if wp.abs(off[k])>=pad:
                return False
        else:
            lo=(-pad-off[k])/step[k]
            hi=(pad-off[k])/step[k]
            near=wp.max(near,wp.min(lo,hi))
            far=wp.min(far,wp.max(lo,hi))
    return near<=far


@wp.func
def _segment_distance(point:wp.vec2,a:wp.vec2,b:wp.vec2):
    d=b-a
    t=wp.clamp(wp.dot(point-a,d)/wp.max(1.,wp.dot(d,d)),0.,1.)
    return wp.length(point-a-t*d)


@wp.func
def _weight(weights:wp.array3d(dtype=float),w:int,t:int,k:int):
    return wp.exp(2.7725887*(wp.clamp(weights[w,t,k],0.,1.)-.5))


@wp.func
def _allowed(style:int,a:int,time:float,golden:int):
    if a>=9:
        return True
    if golden==1:
        return a==0 or a==1
    if style==0:
        return a==0 or a==1
    if style==1:
        return a==0 or a==1 or a==2 or a==8
    if style==2:
        return a==0 or a==1 or a==2 or a==3
    if style==3:
        return a==4
    if style==4:
        return a==0 or a==1 or (a==5 and time<10.)
    if style==5:
        return a==0 or a==1 or a==6
    if style==6:
        return a==0 or a==1 or a==2 or a==7
    if style==7:
        return a==0 or a==1 or a==2 or a==8
    return True


@wp.kernel(enable_backward=False)
def _context(cars:wp.array3d(dtype=float),pieces:wp.array4d(dtype=float),ticks:wp.array(dtype=int),
             active:wp.array(dtype=int),action:wp.array2d(dtype=int),phase:wp.array2d(dtype=int),
             state:wp.array3d(dtype=float),context:wp.array3d(dtype=float),due:wp.array2d(dtype=int)):
    w,t=wp.tid()
    due[w,t]=0
    if active[w]==0:
        return
    now=float(ticks[w])*.005
    pos=wp.vec2(cars[w,t,0],cars[w,t,1])
    own=float(0.)
    opp=float(0.)
    count=float(0.)
    uncertain=float(0.)
    cluster=float(0.)
    for j in range(32):
        age=pieces[w,t,j,4]
        if age<0. or age>2.:
            continue
        p=wp.vec2(pieces[w,t,j,0],pieces[w,t,j,1])
        label=pieces[w,t,j,2]
        value=pieces[w,t,j,3]
        count+=1.
        if label<0. or value<=0.:
            uncertain+=1.
        if wp.abs(p[0]-1500.)<360. and wp.abs(p[1]-1000.)<360.:
            cluster+=1.
        if _in_goal(p,t):
            own+=_own_value(label,value,t)
        if _in_goal(p,1-t):
            opp+=_own_value(label,value,1-t)
    home=wp.vec2(200.+float(t)*2600.,1000.)
    away=wp.vec2(2800.-float(t)*2600.,1000.)
    # Opposing goal memory can be cleared only near a recently inspected goal
    # or by expiry. The referee score and the opponent's tracks are inaccessible.
    if wp.length(pos-home)<650. or own>0.:
        state[w,t,0]=own
        state[w,t,1]=now
    if wp.length(pos-away)<650. or opp>0.:
        state[w,t,2]=opp
        state[w,t,3]=now
    if now-state[w,t,1]>14.:
        state[w,t,0]=0.
    if now-state[w,t,3]>14.:
        state[w,t,2]=0.
    margin=state[w,t,0]-state[w,t,2]
    context[w,t,0]=margin
    context[w,t,1]=count
    context[w,t,2]=uncertain/wp.max(1.,count)
    context[w,t,3]=cluster
    context[w,t,4]=wp.length(pos-away)
    context[w,t,5]=wp.max(0.,now-state[w,t,3])
    context[w,t,6]=own
    context[w,t,7]=opp
    current=action[w,t]
    due_now=(current<0 or (phase[w,t]>=4 and current!=11) or now>=state[w,t,5])
    if (current==9 or current==8) and state[w,t,10]<1. and count>=2.:
        due_now=True
    if current>=0 and now-state[w,t,4]>1.25 and wp.abs(margin-state[w,t,6])>=3.:
        due_now=True
    if current>=0 and now-state[w,t,7]>1.5:
        old=wp.vec2(state[w,t,8],state[w,t,9])
        if wp.length(pos-old)<38.:
            due_now=True
        state[w,t,7]=now
        state[w,t,8]=pos[0]
        state[w,t,9]=pos[1]
    if due_now:
        due[w,t]=1


@wp.func
def _style_bonus(style:int,a:int,margin:float,now:float,cluster:float,unknown:float,threat:float,
                 own:float,enemy:float,cnt:float,heavy:float,eta:float):
    # Different action libraries, time windows, risk appetite and information
    # priorities. A bonus applies only to a physically eligible candidate.
    bonus=float(0.)
    if style==1 and a==2:
        bonus+=2.8
    if style==2 and a==3:
        bonus+=3.
    if style==4 and a==5 and now<10.:
        bonus+=9.
    if style==5 and a==6:
        bonus+=wp.where(now<10.,8.,.9)
    if style==9:
        bonus+=wp.where(a==0,.9*own,wp.where(a==3,1.3,0.))
    elif style==10:
        bonus+=wp.where(a==7 and margin>0.,5.,0.)+wp.where(a==2 and margin<=0.,3.,0.)
    elif style==11:
        bonus+=wp.where(a==4 and enemy>own,2.8+.22*enemy,wp.where(a==6,1.7,0.))
    elif style==12:
        bonus+=wp.where(a==5 and now<8. and cluster>4.,6.,0.)
        bonus+=wp.where(a==2 and now>80.,4.,0.)+wp.where(a==7 and margin>0. and now>100.,4.,0.)
    elif style==13:
        bonus-=.45*eta+1.3*unknown+.8*threat
        if a==7 and margin>0.:
            bonus+=4.
    elif style==14:
        bonus+=wp.where(a==5 and cluster>6. and now<18.,6.+.35*cnt,0.)
        bonus+=wp.where(a==0 and now>=18.,.5*own,0.)
    elif style==15:
        bonus+=wp.where(a==3 or a==2,2.+.42*enemy,wp.where(a==4 and enemy>own,2.,0.))
    elif style==16:
        bonus+=wp.where(a==8,3.4*unknown+1.,0.)+wp.where(a==2,.7*enemy,0.)
    elif style==17:
        bonus+=wp.where(a==0 or a==2,.95*heavy-.18*cnt,0.)
    elif style==18:
        if margin<-.7 and (a==0 or a==2):
            bonus+=.4*own+.6*enemy+1.
        if margin>.7 and a==4 and enemy>own:
            bonus+=3.
    elif style==19:
        if (threat>0. and a==3) or (threat<=0. and a==0):
            bonus+=2.6
        if margin>0. and now>90. and (a==7 or a==4):
            bonus+=4.
    return bonus


@wp.kernel(enable_backward=False)
def _propose(cars:wp.array3d(dtype=float),pieces:wp.array4d(dtype=float),ticks:wp.array(dtype=int),
             due:wp.array2d(dtype=int),styles:wp.array2d(dtype=int),weights:wp.array3d(dtype=float),
             context:wp.array3d(dtype=float),count_commits:wp.array2d(dtype=int),golden:int,
             scores:wp.array3d(dtype=float),options:wp.array4d(dtype=float)):
    w,t,c=wp.tid()
    if due[w,t]==0:
        return
    scores[w,t,c]=BAD
    now=float(ticks[w])*.005
    remaining=wp.where(golden==1,60.,120.)-now
    me=wp.vec2(cars[w,t,0],cars[w,t,1])
    adversary=wp.vec2(cars[w,t,2],cars[w,t,3])
    style=styles[w,t]
    margin=context[w,t,0]
    total=context[w,t,1]
    unknown=context[w,t,2]
    cluster=context[w,t,3]
    if style>=20:
        style=choose_expert(style,now,margin,total,unknown,cluster,context[w,t,6],context[w,t,7],
                            context[w,t,4],context[w,t,5],adversary[0]>=0.,golden)
    home_x=200.+2600.*float(t)
    away_x=3000.-home_x
    a=int(c/64)
    r0=me
    r1=me
    start=me
    end=me
    score=float(BAD)
    own_delta=float(0.)
    opp_delta=float(0.)
    eta=float(.8)
    if c>=448:
        key=c-448
        a=int(11)
        if key<2:
            a=7
        elif key<4:
            a=8
        elif key<6:
            a=9
        if not _allowed(style,a,now,golden):
            return
        y=wp.where(key%2==0,650.,1350.)
        if a==7:
            if margin<=0. and context[w,t,6]<=0.:
                return
            start=wp.vec2(wp.where(t==0,520.,2480.),y)
            score=wp.where(style==6,4.,.2)+.65*wp.min(10.,wp.max(0.,margin))*_weight(weights,w,t,11)
        elif a==8:
            if wp.abs(me[0]-away_x)<410. and wp.abs(me[1]-y)<310.:
                return
            start=wp.vec2(away_x,y)
            score=(_weight(weights,w,t,9)*(.4+wp.min(2.,context[w,t,5]/12.)+unknown))
            if style==7 and now<9.:
                score+=18.
            if style==1:
                score+=wp.min(2.,context[w,t,5]/5.)
        elif a==9:
            side=float(t)
            if now<12.:
                start=wp.vec2(1240.+520.*side,y)
            else:
                hop=((int(now/5.)+t+key)%4)
                start=wp.vec2(wp.where(hop<2,850.,2150.),wp.where(hop%2==0,590.,1410.))
            score=wp.where(total<1.,2.8,.025)
        else:
            score=wp.where(remaining<1.5,1.,-.6)
        end=start
        # Try both L-shaped paths without crossing an observed opponent.
        r0=wp.vec2(start[0],me[1])
        if _blocked(me,r0,adversary,300.) or _blocked(r0,start,adversary,300.):
            r0=wp.vec2(me[0],start[1])
            if _blocked(me,r0,adversary,300.) or _blocked(r0,start,adversary,300.):
                if a!=11:
                    return
        r1=r0
        eta=.4+(wp.length(me-r0)+wp.length(r0-start))/650.
        if a!=11 and (eta>remaining or wp.length(me-start)<38.):
            return
        if a==7 or a==8:
            score+=_style_bonus(style,a,margin,now,cluster,unknown,0.,0.,0.,0.,0.,eta)
        score=score/(1.+.14*eta*_weight(weights,w,t,7))
    else:
        if not _allowed(style,a,now,golden):
            return
        anchor=c%32
        variant=int(c/32)%2
        if pieces[w,t,anchor,4]<0. or pieces[w,t,anchor,4]>2.:
            return
        ax=pieces[w,t,anchor,0]
        ay=pieces[w,t,anchor,1]
        axis=int(1)
        lane=wp.clamp(wp.round(ax/75.)*75.,150.,2850.)
        sign=wp.where(variant==0,-1.,1.)
        dest=float(1000.)
        if a==0:
            if ay<650. or ay>1350.:
                return
            axis=0
            lane=wp.clamp(wp.round(ay/60.)*60.,780.,1220.)
            sign=wp.where(t==0,-1.,1.)
            dest=home_x
        elif a==1:
            dest=wp.where(sign>0.,950.,1050.)
            if (dest-ay)*sign<100.:
                return
        elif a==2:
            if not _in_goal(wp.vec2(ax,ay),1-t):
                return
            dest=wp.where(sign>0.,1430.,570.)
        elif a==3:
            if ax<500. or ax>2500. or ay<695. or ay>1305.:
                return
            dest=wp.where(sign>0.,1390.,610.)
        elif a==4:
            dest=wp.where(sign>0.,1956.5,43.5)
        elif a==5:
            if wp.abs(ax-1500.)>460. or wp.abs(ay-1000.)>420.:
                return
            dest=wp.where(sign>0.,1520.,480.)
        else:
            dest=wp.where(sign>0.,1590.,410.)
        length=wp.where(axis==0,3000.,2000.)
        front=sign*dest
        rear=float(1.e6)
        for j in range(32):
            age=pieces[w,t,j,4]
            if age<0. or age>2.:
                continue
            p=wp.vec2(pieces[w,t,j,0],pieces[w,t,j,1])
            u=sign*p[axis]
            if wp.abs(p[1-axis]-lane)<=171. and u<front-16.:
                if a!=0 or variant==0 or u>=sign*ax-8.:
                    rear=wp.min(rear,u)
        if rear>1.e5:
            return
        s=wp.clamp(sign*(rear-225.5),150.,length-150.)
        e=wp.clamp(dest-sign*183.5,150.,length-150.)
        if sign*(e-s)<55.:
            return
        start=_axis(s,lane,axis)
        end=_axis(e,lane,axis)
        if _blocked(start,end,adversary,304.):
            return
        # Enter from behind the strip; detour along the nearer flank then try
        # the opposite flank if the observed car blocks it.
        lane_size=wp.where(axis==0,2000.,3000.)
        side=wp.where(me[1-axis]>=lane,1.,-1.)
        ok=int(0)
        for attempt in range(2):
            skirt=wp.clamp(lane+side*wp.where(attempt==0,1.,-1.)*350.,150.,lane_size-150.)
            va=_axis(me[axis],skirt,axis)
            vb=_axis(s,skirt,axis)
            if sign*(me[axis]-s)<30.:
                va=me
                vb=_axis(s,me[1-axis],axis)
            if not _blocked(me,va,adversary,305.) and not _blocked(va,vb,adversary,305.) and not _blocked(vb,start,adversary,305.):
                r0=va
                r1=vb
                ok=1
                break
        if ok==0:
            return
        path=wp.length(me-r0)+wp.length(r0-r1)+wp.length(r1-start)
        eta=.50+(path+1.16*wp.length(start-end))/650.
        if eta>remaining+.1:
            return
        own=float(0.)
        enemy=float(0.)
        progress=float(0.)
        denied=float(0.)
        push_count=float(0.)
        protect=float(0.)
        heavy=float(0.)
        flank_hit=float(0.)
        offlane=float(0.)
        egoal_chances=float(0.)
        targets=float(0.)
        for j in range(32):
            age=pieces[w,t,j,4]
            if age<0. or age>2.:
                continue
            p=wp.vec2(pieces[w,t,j,0],pieces[w,t,j,1])
            if _segment_distance(p,r0,r1)<165. or _segment_distance(p,r1,start)<165.:
                flank_hit+=1.
            lateral=wp.abs(p[1-axis]-lane)
            u=sign*p[axis]
            if lateral>183.5 or u<sign*s+145. or u>sign*e+183.5:
                continue
            factor=(1.-.18*wp.min(age,2.))*wp.clamp((185.-lateral)/34.,.2,1.)
            ow=_own_value(pieces[w,t,j,2],pieces[w,t,j,3],t)
            ew=_own_value(pieces[w,t,j,2],pieces[w,t,j,3],1-t)
            # Approximate dense compression along the pusher normal. Both
            # colors move together including accidental approach contacts.
            packed=wp.clamp((u-rear)*.20,0.,115.)
            to=wp.clamp(e+sign*(183.5+packed),33.5,length-33.5)
            pp=_axis(to,p[1-axis],axis)
            own+=ow*factor
            enemy+=ew*factor
            push_count+=factor
            heavy=wp.max(heavy,wp.max(ow,ew)*factor)
            own_delta+=ow*factor*(float(_in_goal(pp,t))-float(_in_goal(p,t)))
            opp_delta+=ew*factor*(float(_in_goal(pp,1-t))-float(_in_goal(p,1-t)))
            if _in_goal(p,t) and not _in_goal(pp,t):
                protect+=ow*factor
            if _in_goal(pp,t) and not _in_goal(p,t):
                egoal_chances+=factor*wp.where(pieces[w,t,j,2]<0.,.5,wp.where(int(pieces[w,t,j,2])==t,1.,0.))
            progress+=ow*factor*(_dist_goal(p,t)-_dist_goal(pp,t))/1100.
            denied+=ew*factor*(_dist_goal(pp,1-t)-_dist_goal(p,1-t))/1100.
            if p[1]>733.5 and p[1]<1266.5 and (pp[1]<733.5 or pp[1]>1266.5):
                offlane+=factor*(ew-.55*ow)
            if a==2 and _in_goal(p,1-t):
                targets+=ew*factor
            elif a==4 and wp.min(p[1],2000.-p[1])>100.5:
                targets+=factor
        if push_count<.18 or (a==2 and (targets<.25 or opp_delta>=-.05)) or (a==3 and offlane<.25) or (a==4 and targets<.2):
            return
        threat=float(0.)
        if adversary[0]>=0.:
            threat=wp.clamp((750.-_segment_distance(adversary,start,end))/400.,0.,2.)
        score=own_delta*_weight(weights,w,t,0)-opp_delta*_weight(weights,w,t,1)
        score+=.42*progress*_weight(weights,w,t,2)+.17*denied
        if a==3:
            score+=(1.+.35*threat)*offlane*.65*_weight(weights,w,t,3)
        if a==4:
            score+=(enemy-.68*own)*.65*_weight(weights,w,t,4)
            if style==3:
                score+=1.9*push_count
        if a==5 or a==6:
            score+=(.34*push_count+.12*(enemy-own))*_weight(weights,w,t,5)
        score-=.75*protect*_weight(weights,w,t,6)
        score-=.20*flank_hit+.48*threat*_weight(weights,w,t,8)
        if margin<-.7 and (a==0 or a==2):
            score+=.27*(wp.max(0.,own_delta)+wp.max(0.,-opp_delta))*_weight(weights,w,t,10)
        if margin>.7 and a==4:
            score+=.28*(enemy-own)*_weight(weights,w,t,11)
        score+=_style_bonus(style,a,margin,now,cluster,unknown,threat,own,enemy,push_count,heavy,eta)
        if golden==1:
            score=10.*wp.min(1.,egoal_chances)+.20*progress-.3*flank_hit
        score=score/(.65+.45*eta*_weight(weights,w,t,7))
    scores[w,t,c]=score
    options[w,t,c,0]=float(a)
    options[w,t,c,1]=r0[0]
    options[w,t,c,2]=r0[1]
    options[w,t,c,3]=r1[0]
    options[w,t,c,4]=r1[1]
    options[w,t,c,5]=start[0]
    options[w,t,c,6]=start[1]
    options[w,t,c,7]=end[0]
    options[w,t,c,8]=end[1]
    options[w,t,c,9]=eta
    options[w,t,c,10]=own_delta
    options[w,t,c,11]=opp_delta
    options[w,t,c,12]=float(style)


@wp.func
def _record(w:int,t:int,a:int,action:wp.array2d(dtype=int),commits:wp.array2d(dtype=int),
            switches:wp.array2d(dtype=int),counts:wp.array3d(dtype=int),transitions:wp.array4d(dtype=int)):
    old=action[w,t]
    if old>=0 and old!=a:
        switches[w,t]=switches[w,t]+1
        transitions[w,t,old,a]=transitions[w,t,old,a]+1
    commits[w,t]=commits[w,t]+1
    counts[w,t,a]=counts[w,t,a]+1
    action[w,t]=a


@wp.kernel(enable_backward=False)
def _commit(cars:wp.array3d(dtype=float),ticks:wp.array(dtype=int),due:wp.array2d(dtype=int),
            scores:wp.array3d(dtype=float),options:wp.array4d(dtype=float),
            context:wp.array3d(dtype=float),state:wp.array3d(dtype=float),route:wp.array4d(dtype=float),
            phase:wp.array2d(dtype=int),delta:wp.array3d(dtype=float),action:wp.array2d(dtype=int),
            commits:wp.array2d(dtype=int),switches:wp.array2d(dtype=int),counts:wp.array3d(dtype=int),
            transitions:wp.array4d(dtype=int),experts:wp.array2d(dtype=int),
            expert_switches:wp.array2d(dtype=int)):
    w,t=wp.tid()
    if due[w,t]==0:
        return
    best=float(BAD)
    best_c=int(-1)
    for c in range(CANDIDATES):
        if scores[w,t,c]>best:
            best=scores[w,t,c]
            best_c=c
    now=float(ticks[w])*.005
    move=int(11)
    eta=float(.7)
    if best_c>=0:
        active_expert=int(options[w,t,best_c,12])
        if experts[w,t]>=0 and experts[w,t]!=active_expert:
            expert_switches[w,t]=expert_switches[w,t]+1
        experts[w,t]=active_expert
        move=int(options[w,t,best_c,0])
        eta=options[w,t,best_c,9]
        for k in range(4):
            route[w,t,k,0]=options[w,t,best_c,1+2*k]
            route[w,t,k,1]=options[w,t,best_c,2+2*k]
        delta[w,t,0]=options[w,t,best_c,10]
        delta[w,t,1]=options[w,t,best_c,11]
    else:
        for k in range(4):
            route[w,t,k,0]=cars[w,t,0]
            route[w,t,k,1]=cars[w,t,1]
        delta[w,t,0]=0.
        delta[w,t,1]=0.
    _record(w,t,move,action,commits,switches,counts,transitions)
    state[w,t,4]=now
    state[w,t,5]=now+wp.where(move==11,.8,1.5+1.65*eta)
    state[w,t,6]=context[w,t,0]
    state[w,t,7]=now
    state[w,t,8]=cars[w,t,0]
    state[w,t,9]=cars[w,t,1]
    state[w,t,10]=context[w,t,1]
    phase[w,t]=0


@wp.kernel(enable_backward=False)
def _follow(cars:wp.array3d(dtype=float),ticks:wp.array(dtype=int),active:wp.array(dtype=int),
            state:wp.array3d(dtype=float),route:wp.array4d(dtype=float),phase:wp.array2d(dtype=int),
            action:wp.array2d(dtype=int),commits:wp.array2d(dtype=int),switches:wp.array2d(dtype=int),
            counts:wp.array3d(dtype=int),transitions:wp.array4d(dtype=int),cmd:wp.array2d(dtype=float)):
    w,t=wp.tid()
    cmd[w,2*t]=0.
    cmd[w,2*t+1]=0.
    if active[w]==0 or action[w,t]==11:
        return
    me=wp.vec2(cars[w,t,0],cars[w,t,1])
    enemy=wp.vec2(cars[w,t,2],cars[w,t,3])
    k=phase[w,t]
    for _ in range(4):
        if k<4:
            p=wp.vec2(route[w,t,k,0],route[w,t,k,1])
            if wp.length(p-me)<32.:
                k+=1
    phase[w,t]=k
    if k>=4:
        return
    target=wp.vec2(route[w,t,k,0],route[w,t,k,1])
    delta=target-me
    distance=wp.length(delta)
    unit=delta/wp.max(distance,.1)
    speed=wp.min(650.,wp.min(distance/.15,wp.sqrt(3600.*wp.max(1.,distance-12.))))
    ahead=me+unit*wp.min(distance,speed*.25)
    if enemy[0]>=0. and _blocked(me,ahead,enemy,302.) and wp.length(ahead-enemy)<wp.length(me-enemy):
        # Side-step away from the observed challenger; never drive into a car
        # to hold a lane. Keep it as an actual executed maneuver in the log.
        off=me-enemy
        axis=int(0)
        if wp.abs(off[0])>wp.abs(off[1]):
            axis=1
        side=wp.where(off[axis]>=0.,1.,-1.)
        if wp.abs(off[axis])<8.:
            side=wp.where(t==0,1.,-1.)
        span=wp.where(axis==0,3000.,2000.)
        s=wp.clamp(me[axis]+side*265.,150.,span-150.)
        if wp.abs(s-me[axis])<45.:
            axis=1-axis
            span=wp.where(axis==0,3000.,2000.)
            s=wp.clamp(me[axis]+wp.where(off[axis]>=0.,1.,-1.)*235.,150.,span-150.)
        dest=_axis(s,me[1-axis],axis)
        for j in range(4):
            route[w,t,j,0]=dest[0]
            route[w,t,j,1]=dest[1]
        if action[w,t]!=10:
            _record(w,t,10,action,commits,switches,counts,transitions)
        phase[w,t]=3
        state[w,t,5]=float(ticks[w])*.005+.80
        delta=dest-me
        unit=delta/wp.max(wp.length(delta),1.)
        speed=wp.min(350.,wp.length(delta)/.15)
    cmd[w,2*t]=unit[0]*speed*.001
    cmd[w,2*t+1]=unit[1]*speed*.001


class DevicePolicy:
    """One local controller per side and world; all per-tick math stays on CUDA.

    Weights are absolute normalized parameters, 0.5 neutral. They exponentially
    rescale named utility terms, never vehicle or rule constraints.
    """
    def __init__(self,nworld,policy_ids=None,weights=None,device="cuda:0"):
        self.dev=wp.get_device(device)
        if not self.dev.is_cuda or nworld<1:
            raise ValueError("DevicePolicy requires at least one CUDA world")
        self.n=nworld
        pair=(nworld,2)
        def alloc(shape,dtype):
            return wp.empty(shape,dtype=dtype,device=self.dev)
        if isinstance(policy_ids,int) or policy_ids is None:
            self.policy_ids=wp.full(pair,8 if policy_ids is None else policy_ids,dtype=wp.int32,device=self.dev)
        else:
            self.policy_ids=policy_ids
        self.weights=wp.full((*pair,len(FEATURES)),.5,dtype=wp.float32,device=self.dev) if weights is None else weights
        for arr,shape,dtype in ((self.policy_ids,pair,wp.int32),(self.weights,(*pair,len(FEATURES)),wp.float32)):
            if tuple(arr.shape)!=shape or arr.device!=self.dev or arr.dtype!=dtype:
                raise ValueError("Policy IDs and weights must be CUDA arrays with shape [W,2] and [W,2,12]")
        self.due=alloc(pair,wp.int32)
        self.actions=alloc(pair,wp.int32)
        self.phase=alloc(pair,wp.int32)
        self.commits=alloc(pair,wp.int32)
        self.switches=alloc(pair,wp.int32)
        self.expert_ids=alloc(pair,wp.int32)
        self.expert_switches=alloc(pair,wp.int32)
        self.action_counts=alloc((*pair,len(ACTIONS)),wp.int32)
        self.transition_counts=alloc((*pair,len(ACTIONS),len(ACTIONS)),wp.int32)
        self.route=alloc((*pair,4,2),wp.float32)
        self.expected_delta=alloc((*pair,2),wp.float32)
        self.context=alloc((*pair,8),wp.float32)
        self.state=alloc((*pair,11),wp.float32)
        self.scores=alloc((*pair,CANDIDATES),wp.float32)
        self.options=alloc((*pair,CANDIDATES,13),wp.float32)
        self.all_active=wp.full(nworld,1,dtype=wp.int32,device=self.dev)
        self.reset()

    def reset(self):
        self.actions.fill_(-1)
        self.expert_ids.fill_(-1)
        for a in (self.due,self.phase,self.commits,self.switches,self.expert_switches,self.action_counts,
                  self.transition_counts,self.route,self.expected_delta,self.context,self.state):
            a.zero_()

    def control(self,cars,pieces,ticks,cmd,golden=False,active=None):
        live=self.all_active if active is None else active
        grid=(self.n,2)
        wp.launch(_context,grid,[cars,pieces,ticks,live,self.actions,self.phase,self.state,
                                 self.context,self.due],device=self.dev)
        wp.launch(_propose,(*grid,CANDIDATES),[cars,pieces,ticks,self.due,self.policy_ids,self.weights,
                  self.context,self.commits,int(golden),self.scores,self.options],device=self.dev)
        wp.launch(_commit,grid,[cars,ticks,self.due,self.scores,self.options,self.context,self.state,
                  self.route,self.phase,self.expected_delta,self.actions,self.commits,self.switches,
                  self.action_counts,self.transition_counts,self.expert_ids,self.expert_switches],device=self.dev)
        wp.launch(_follow,grid,[cars,ticks,live,self.state,self.route,self.phase,self.actions,self.commits,
                  self.switches,self.action_counts,self.transition_counts,cmd],device=self.dev)
        return cmd


@wp.kernel(enable_backward=False)
def _observed_fixture(cars:wp.array3d(dtype=float),pieces:wp.array4d(dtype=float),
                      ticks:wp.array(dtype=int),change:int):
    w,t,j=wp.tid()
    if j==0:
        cars[w,t,0]=wp.where(t==0,2250.,2800.)
        cars[w,t,1]=wp.where(t==0,1200.,200.)
        cars[w,t,2]=-1.
        cars[w,t,3]=-1.
        if t==0:
            ticks[w]=wp.where(change!=0,2270,2000)
    for k in range(5):
        pieces[w,t,j,k]=-1.
    opposite=(w==1)
    if change!=0:
        opposite=not opposite
    if t==0 and j<2:
        pieces[w,t,j,0]=wp.where(opposite,2780.,1500.)+55.*float(j)
        pieces[w,t,j,1]=1000.+75.*float(j)
        pieces[w,t,j,2]=wp.where(opposite,1.,0.)
        pieces[w,t,j,3]=wp.where(j==0,10.,5.)
        pieces[w,t,j,4]=0.
    if w==2 and t==1 and j<2:
        # Deliberately different opponent-private tracks. World 0's and 2's
        # red observation, pose and simulated time stay bit-identical.
        pieces[w,t,j,0]=230.+float(j)*80.
        pieces[w,t,j,1]=940.
        pieces[w,t,j,2]=0.
        pieces[w,t,j,3]=10.
        pieces[w,t,j,4]=0.


@wp.kernel(enable_backward=False)
def _audit_commit(change:int,gold:int,acts:wp.array2d(dtype=int),exp:wp.array2d(dtype=int),
                  ec:wp.array2d(dtype=int),events:wp.array2d(dtype=int),cmd:wp.array2d(dtype=float),
                  route:wp.array4d(dtype=float),errors:wp.array(dtype=int)):
    w=wp.tid()
    against=(w==1)
    if change!=0:
        against=not against
    expert=wp.where(against,1,0)
    if gold!=0:
        expert=0
    if exp[w,0]!=expert:
        wp.atomic_add(errors,0,1)
    if gold==0 and acts[w,0]!=wp.where(against,2,0):
        wp.atomic_add(errors,0,1)
    if gold==0 and (ec[w,0]!=change or events[w,0]!=change+1):
        wp.atomic_add(errors,0,1)
    if wp.length(wp.vec2(cmd[w,0],cmd[w,1]))>.651:
        wp.atomic_add(errors,0,1)
    if w==2:
        for k in range(4):
            for h in range(2):
                if wp.abs(route[0,0,k,h]-route[2,0,k,h])>.001:
                    wp.atomic_add(errors,0,1)


def validate(output=None):
    """Construct fixtures and evaluate assertions on CUDA; copy only the final audit for display."""
    import json
    from pathlib import Path
    dev=wp.get_device("cuda:0")
    if not dev.is_cuda:
        raise RuntimeError("GPU validation requires CUDA")
    c=DevicePolicy(3,20,device=dev)
    cars=wp.empty((3,2,4),dtype=float,device=dev)
    pieces=wp.empty((3,2,32,5),dtype=float,device=dev)
    ticks=wp.zeros(3,dtype=int,device=dev)
    cmd=wp.zeros((3,4),dtype=float,device=dev)
    errors=wp.zeros(1,dtype=int,device=dev)
    frames=[]
    for change,gold in ((0,0),(1,0),(0,1)):
        if gold:
            c.reset()
        wp.launch(_observed_fixture,(3,2,32),[cars,pieces,ticks,change],device=dev)
        c.control(cars,pieces,ticks,cmd,golden=bool(gold))
        wp.launch(_audit_commit,3,[change,gold,c.actions,c.expert_ids,c.expert_switches,c.commits,cmd,
                                  c.route,errors],device=dev)
        frames.append(dict(changed_frame=change,golden=gold,actions=c.actions.numpy().tolist(),
                           experts=c.expert_ids.numpy().tolist(),expert_switches=c.expert_switches.numpy().tolist(),
                           commit_events=c.commits.numpy().tolist()))
    result=dict(device=dev.name,errors=int(errors.numpy()[0]),frames=frames,
                action_names=ACTIONS,policy_names=POLICY_NAMES)
    if output:
        Path(output).write_text(json.dumps(result,indent=2),encoding="utf8")
    if result["errors"]:
        raise RuntimeError(f"CUDA policy audit failed: {result}")
    return result


if __name__=="__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser(description="Validate local changes and committed expert selection on CUDA")
    parser.add_argument("--out",help="Optional JSON audit output")
    args=parser.parse_args()
    print(json.dumps(validate(args.out),indent=2))
