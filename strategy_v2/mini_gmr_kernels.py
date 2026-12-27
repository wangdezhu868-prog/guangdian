"""Local Mini reference target response and independent 5 ms proximity counters."""
import warp as wp


@wp.func
def smooth_axis(prev:float,target:float):
    step=wp.float32(0.01)
    x=wp.float32(0.0)
    if target>0.0:
        x=prev+step
    elif target<0.0:
        x=prev-step
    return wp.clamp(x,-wp.abs(target),wp.abs(target))


@wp.kernel(enable_backward=False)
def apply(
    t:int,k:int,align:int,side:wp.array(dtype=int),active:wp.array(dtype=int),
    schedule:wp.array2d(dtype=int),delay:wp.array(dtype=int),dr:wp.array2d(dtype=float),
    cmd:wp.array2d(dtype=float),executed:wp.array2d(dtype=float),memory:wp.array2d(dtype=float),
    counts:wp.array2d(dtype=int),fouls:wp.array3d(dtype=int),prior:wp.array2d(dtype=float)
):
    w=wp.tid()
    j=side[w]*2
    if active[w]==0:
        executed[w,j]=0.0
        executed[w,j+1]=0.0
        return
    mode=schedule[w,0]
    # Once per period save the source target. Preserve the original controller
    # for the other seat. Mode -1 is solely the frozen 0.5 protocol check.
    if k==0:
        if mode>=0 and counts[w,0]!=fouls[w,side[w],2]:
            for r in range(8):
                memory[w,r]=0.0
            counts[w,0]=fouls[w,side[w],2]
            counts[w,4]=0
            prior[w,0]=0.0
            prior[w,1]=0.0
        for a in range(2):
            new=cmd[w,j+a]
            if mode<0:
                new=executed[w,j+a]
            old=memory[w,a]
            if mode<0:
                memory[w,4+a]=old
            memory[w,a]=new
            memory[w,2+a]=wp.where(mode>=0 and delay[w]!=0,old,new)
        if align==1 and delay[w]!=0 and t==0 and mode<0:
            memory[w,2]=0.0
            memory[w,3]=0.0
    src=t
    if align==1 and delay[w]!=0:
        src=t-1
    arrival=int(30)
    if src>=0:
        arrival=schedule[w,2+src]
    if mode>=0 and (k%2)!=schedule[w,1]:
        if k==0:
            executed[w,j]=prior[w,0]
            executed[w,j+1]=prior[w,1]
        return
    if k==arrival:
        counts[w,6]+=1
    flipped=int(0)
    for a in range(2):
        prev=memory[w,4+a]
        next_value=prev
        if k==arrival:
            next_value=memory[w,2+a]
        memory[w,4+a]=next_value
        target=next_value
        if next_value*prev<0.0:
            flipped=1
            if mode==2:
                target=0.0
        if mode>0:
            target=smooth_axis(memory[w,6+a],target)
        memory[w,6+a]=target
    counts[w,1]+=flipped
    req=wp.vec2(memory[w,6],memory[w,7])
    if mode>=0:
        # DR represents a plant speed cap, downstream of the firmware target.
        vmax=dr[w,1]
        lat=vmax*dr[w,2]
        req=wp.vec2(req[0],wp.clamp(req[1],-lat,lat))
        req=req*wp.min(1.0,vmax/wp.max(wp.length(req),1.0e-8))
    executed[w,j]=req[0]
    executed[w,j+1]=req[1]
    prior[w,0]=req[0]
    prior[w,1]=req[1]


@wp.kernel(enable_backward=False)
def observe(side:wp.array(dtype=int),active:wp.array(dtype=int),flags:wp.array(dtype=int),
            q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),
            executed:wp.array2d(dtype=float),counts:wp.array2d(dtype=int)):
    w=wp.tid()
    # Inspect the state after every 5 ms step, including the scoring step only.
    if active[w]==0 or counts[w,7]!=0:
        return
    counts[w,7]=flags[w]
    counts[w,8]+=1
    j=side[w]*2
    other=2-j
    d=wp.vec2(q[w,other]-q[w,j],q[w,other+1]-q[w,j+1])
    near=wp.max(wp.abs(d[0]),wp.abs(d[1]))
    if near<=0.294:
        counts[w,2]+=1
    u=d/wp.max(wp.length(d),1.0e-5)
    approach=wp.dot(wp.vec2(executed[w,j],executed[w,j+1]),u)
    toward=wp.dot(wp.vec2(v[w,j],v[w,j+1]),u)
    if near<=0.309 and approach>0.30 and toward>0.22:
        counts[w,3]+=1
    if near<=0.309 and approach>0.12:
        counts[w,4]+=1
        counts[w,5]=wp.max(counts[w,5],counts[w,4])
    else:
        counts[w,4]=0
