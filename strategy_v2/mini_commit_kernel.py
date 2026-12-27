"""Skill-10 interruptions evaluated on fresh network calls only."""
import warp as wp
from strategy_v2.mini_plan_warp import cost
from strategy_v2.skills import BAD_SCORE


@wp.kernel(enable_backward=False)
def insert(offset:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
           scores:wp.array2d(dtype=float),routes:wp.array3d(dtype=float),
           features:wp.array3d(dtype=float),best:wp.array3d(dtype=float),
           aff:wp.array4d(dtype=float),selected:wp.array4d(dtype=float),
           pphase:wp.array3d(dtype=int),stats:wp.array2d(dtype=int)):
    w=wp.tid()
    if active[w]==0:
        return
    s=seat[w]
    j=w+offset
    score=float(BAD_SCORE)
    slot=int(-1)
    for k in range(64):
        if scores[j,k]>score:
            slot=k
            score=scores[j,k]
    if slot>=0 and score>best[w,s,10]+0.0001:
        best[w,s,10]=score
        for k in range(12):
            selected[w,s,10,k]=routes[j,slot,k]
        for k in range(6):
            aff[w,s,10,k]=features[j,slot,k]
        pphase[w,s,10]=3
        stats[w,0]+=1


@wp.kernel(enable_backward=False)
def gate(t:int,n:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
         cars:wp.array3d(dtype=float),ticks:wp.array(dtype=int),
         selected:wp.array4d(dtype=float),aff:wp.array4d(dtype=float),
         skill:wp.array2d(dtype=int),phase:wp.array2d(dtype=int),start:wp.array2d(dtype=int),
         route:wp.array4d(dtype=float),meta:wp.array3d(dtype=float),stall:wp.array3d(dtype=float),
         chosen:wp.array2d(dtype=int),do_switch:wp.array2d(dtype=int),
         stats:wp.array2d(dtype=int),memory:wp.array2d(dtype=float),trace:wp.array3d(dtype=float)):
    w=wp.tid()
    if active[w]==0:
        return
    s=seat[w]
    mode=w//n
    req=chosen[w,s]
    cur=skill[w,s]
    if t%2==1:
        if do_switch[w,s]!=0:
            stats[w,7]=1
        if req==10:
            stats[w,1]+=1
        return
    streak=int(memory[w,0])
    memory[w,0]=0.0
    if req!=10:
        return
    stats[w,2]+=1
    raw=do_switch[w,s]
    if raw!=0:
        stats[w,3]+=1
    k=phase[w,s]
    pp=start[w,s]
    birth=meta[w,s,0]
    now=float(ticks[w])*0.005
    me=wp.vec2(cars[w,s,0],cars[w,s,1])
    stalled=now-stall[w,s,0]>1.35 and wp.length(me-wp.vec2(stall[w,s,1],stall[w,s,2]))<35.0
    feasible=aff[w,s,10,0]>0.5
    alive=cur>=0 and k<6 and now<meta[w,s,1] and not stalled
    pushing=k>=pp and pp<5
    denied=feasible and alive and raw==0 and cur!=10
    old=float(0.0)
    new=float(0.0)
    viable=int(0)
    bits=int(0)
    count=int(0)
    if denied:
        stats[w,4]+=1
        if memory[w,1]!=birth or int(memory[w,2])!=cur:
            streak=0
        count=streak+1
        memory[w,0]=float(count)
        memory[w,1]=birth
        memory[w,2]=float(cur)
        a=me
        b=me
        for i in range(6):
            if i>=k:
                p=wp.vec2(route[w,s,i,0],route[w,s,i,1])
                old+=cost(a,p)
                a=p
            q=wp.vec2(selected[w,s,10,2*i],selected[w,s,10,2*i+1])
            new+=cost(b,q)
            b=q
        viable=wp.where(aff[w,s,cur,0]>0.5,1,0)
        if count>=2:
            bits=128
        if not pushing:
            bits=bits | 4
            if count>=2:
                bits=bits | 8
                if t>8:
                    bits=bits | 2
                if count>=3:
                    bits=bits | 16
                if old-new>194.4:
                    bits=bits | 32
                if viable==0:
                    bits=bits | 64
        if (bits & (1<<mode))!=0:
            stats[w,5]+=1
            if stats[w,6]==0:
                stats[w,6]=t+1
            do_switch[w,s]=1
    if mode==0:
        trace[w,t,0]=1.0
        trace[w,t,1]=float(cur)
        trace[w,t,2]=float(k)
        trace[w,t,3]=float(pp)
        trace[w,t,4]=birth
        trace[w,t,5]=meta[w,s,1]
        trace[w,t,6]=now
        trace[w,t,7]=float(raw)
        trace[w,t,8]=wp.where(stalled,1.,0.)
        trace[w,t,9]=wp.where(feasible,1.,0.)
        trace[w,t,10]=float(viable)
        trace[w,t,11]=old
        trace[w,t,12]=new
        trace[w,t,13]=float(count)
        trace[w,t,14]=float(bits)
        trace[w,t,15]=cars[w,s,6]


@wp.kernel(enable_backward=False)
def confirm(t:int,n:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
            skill:wp.array2d(dtype=int),meta:wp.array3d(dtype=float),ticks:wp.array(dtype=int),
            stats:wp.array2d(dtype=int),trace:wp.array3d(dtype=float)):
    w=wp.tid()
    if active[w]==0:
        return
    s=seat[w]
    if stats[w,6]==t+1:
        if skill[w,s]!=10 or wp.abs(meta[w,s,0]-float(ticks[w])*0.005)>0.0001:
            stats[w,7]=1
    if w<n and trace[w,t,0]>0.5:
        trace[w,t,16]=float(skill[w,s])
        trace[w,t,17]=meta[w,s,0]
