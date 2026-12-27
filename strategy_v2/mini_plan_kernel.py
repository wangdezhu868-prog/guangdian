"""Observe top rejected candidates and optionally restore one. No access to truth."""
import warp as wp
from strategy_v2.skills import _seg_blocked_car,BAD_SCORE
from strategy_v2.mini_plan_warp import cost


@wp.kernel(enable_backward=False)
def merge(t:int,n:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
          cars:wp.array3d(dtype=float),kin:wp.array3d(dtype=float),
          raw:wp.array3d(dtype=float),scores:wp.array2d(dtype=float),
          routes:wp.array3d(dtype=float),features:wp.array3d(dtype=float),
          best:wp.array3d(dtype=float),aff:wp.array4d(dtype=float),selected:wp.array4d(dtype=float),
          pphase:wp.array3d(dtype=int),stats:wp.array2d(dtype=int),trace:wp.array3d(dtype=float)):
    w=wp.tid()
    mode=w//n
    s=seat[w]
    if active[w]==0:
        return
    old=float(BAD_SCORE)
    slot=int(-1)
    candidate=int(-1)
    alt=float(BAD_SCORE)
    lost=int(-1)
    ls=float(BAD_SCORE)
    cnt=int(0)
    for i in range(64):
        x=raw[w,s,640+i]
        y=scores[w,i]
        if x>old:
            slot=i
            old=x
        if y>alt:
            candidate=i
            alt=y
        if x==BAD_SCORE and y>BAD_SCORE:
            cnt+=1
            if y>ls:
                ls=y
                lost=i
        # Mode 1 keeps both vetoes. Verify all slots against the baseline
        # evaluator in every world of that arm, not only the winning slot.
        if mode==1 and wp.abs(x-y)>0.0001:
            stats[w,0]=1
    if best[w,s,10]!=old or ((slot>=0)!=(aff[w,s,10,0]>0.5)):
        stats[w,0]=1
    if slot>=0:
        stats[w,1]+=1
    if candidate>=0 and alt>old+0.0001:
        stats[w,2]+=1
        if mode>=2:
            if stats[w,3]==0:
                stats[w,3]=t+1
            best[w,s,10]=alt
            for k in range(12):
                selected[w,s,10,k]=routes[w,candidate,k]
            for k in range(6):
                aff[w,s,10,k]=features[w,candidate,k]
            pphase[w,s,10]=3
    if mode!=0:
        return
    trace[w,t,0]=float(slot)
    trace[w,t,1]=float(candidate)
    trace[w,t,2]=float(lost)
    trace[w,t,3]=float(cnt)
    trace[w,t,4]=old
    trace[w,t,5]=alt
    trace[w,t,6]=ls
    if lost<0:
        return
    if kin[w,s,0]<0.0 or kin[w,s,4]>=1.8:
        stats[w,0]=1
        return
    enemy=wp.vec2(kin[w,s,0],kin[w,s,1])
    p=wp.vec2(cars[w,s,0],cars[w,s,1])
    trace[w,t,7]=kin[w,s,4]
    trace[w,t,8]=cars[w,s,6]
    trace[w,t,9]=p[0]
    trace[w,t,10]=p[1]
    trace[w,t,11]=enemy[0]
    trace[w,t,12]=enemy[1]
    reason=int(0)
    for k in range(4):
        nxt=wp.vec2(routes[w,lost,2*k],routes[w,lost,2*k+1])
        trace[w,t,13+2*k]=nxt[0]
        trace[w,t,14+2*k]=nxt[1]
        if _seg_blocked_car(p,nxt,enemy,wp.where(k==3,315.0,318.0)):
            reason=reason | wp.where(k==3,1,wp.where(wp.length(nxt-p)<0.001,4,2))
        p=nxt
    if reason==0:
        stats[w,0]=1
    trace[w,t,21]=float(reason)
    trace[w,t,22]=features[w,lost,4]
    trace[w,t,23]=features[w,lost,5]


@wp.kernel(enable_backward=False)
def reconsider(t:int,n:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
               cars:wp.array3d(dtype=float),ticks:wp.array(dtype=int),
               selected:wp.array4d(dtype=float),aff:wp.array4d(dtype=float),
               skill:wp.array2d(dtype=int),phase:wp.array2d(dtype=int),
               route:wp.array4d(dtype=float),meta:wp.array3d(dtype=float),stall:wp.array3d(dtype=float),
               chosen:wp.array2d(dtype=int),do_switch:wp.array2d(dtype=int),
               stats:wp.array2d(dtype=int),trace:wp.array3d(dtype=float)):
    w=wp.tid()
    if active[w]==0:
        return
    mode=w//n
    s=seat[w]
    if mode==0:
        trace[w,t,24]=float(skill[w,s])
        trace[w,t,25]=float(phase[w,s])
        trace[w,t,26]=float(chosen[w,s])
        trace[w,t,27]=float(do_switch[w,s])
    if skill[w,s]!=10 or phase[w,s]>=6:
        return
    stats[w,4]+=1
    now=float(ticks[w])*0.005
    me=wp.vec2(cars[w,s,0],cars[w,s,1])
    if now>=meta[w,s,1] or do_switch[w,s]!=0:
        return
    if now-stall[w,s,0]>1.35 and wp.length(me-wp.vec2(stall[w,s,1],stall[w,s,2]))<35.0:
        return
    if aff[w,s,10,0]<=0.5:
        stats[w,5]+=1
        if mode==0:
            trace[w,t,28]=1.
        return
    if phase[w,s]>=3 or chosen[w,s]!=10 or t<=8 or now-meta[w,s,0]<0.2999:
        return
    a=me
    b=me
    remaining=float(0.)
    replacement=float(0.)
    for k in range(6):
        if k>=phase[w,s]:
            p=wp.vec2(route[w,s,k,0],route[w,s,k,1])
            remaining+=cost(a,p)
            a=p
        q=wp.vec2(selected[w,s,10,2*k],selected[w,s,10,2*k+1])
        replacement+=cost(b,q)
        b=q
    if remaining-replacement>194.4:
        stats[w,6]+=1
        if mode==0:
            trace[w,t,29]=remaining
            trace[w,t,30]=replacement
        if mode==1 or mode==6:
            if stats[w,7]==0:
                stats[w,7]=t+1
            do_switch[w,s]=1
