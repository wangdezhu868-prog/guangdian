"""Simulation interventions using only camera observations and the active waypoint."""
import warp as wp
from win_lab.device_arena import _new_frame


@wp.kernel(enable_backward=False)
def once(n:int,seat:wp.array(dtype=int),ticks:wp.array(dtype=int),
         src:wp.array3d(dtype=float),dst:wp.array3d(dtype=float)):
    w,s=wp.tid()
    # Omit the held sample only at the opponent filter. Do not mutate sensor
    # buffers, policy inputs of other agents, chess detections or own odometry.
    ignore=w//n==2 and seat[w]==s and not _new_frame(ticks[w])
    for j in range(7):
        x=src[w,s,j]
        if ignore and j>=2:
            x=wp.where(j<4,-1.0,0.0)
        dst[w,s,j]=x


@wp.func
def intersect(off:wp.vec2,step:wp.vec2,pad:float):
    # Closed slab test for an axis-aligned Minkowski sum. Unlike the existing
    # planner's escape rule, an already-overlapping segment is never clear.
    lo=float(0.0)
    hi=float(1.0)
    for j in range(2):
        if wp.abs(step[j])<0.0001:
            if wp.abs(off[j])>pad:
                return False
        else:
            a=(-pad-off[j])/step[j]
            b=(pad-off[j])/step[j]
            lo=wp.max(lo,wp.min(a,b))
            hi=wp.min(hi,wp.max(a,b))
    return lo<=hi


@wp.func
def swept(off:wp.vec2,d:wp.vec2,v:wp.vec2,tau:float,pad:float):
    # Stop at the waypoint, but let the predicted rival keep moving.
    if intersect(off,d-v*tau,pad):
        return True
    return intersect(off+d-v*tau,-v*(0.28-tau),pad)


@wp.kernel(enable_backward=False)
def act(t:int,n:int,seat:wp.array(dtype=int),ticks:wp.array(dtype=int),
        active:wp.array(dtype=int),cars:wp.array3d(dtype=float),kin:wp.array3d(dtype=float),
        phase:wp.array2d(dtype=int),route:wp.array4d(dtype=float),stock:wp.array2d(dtype=int),
        cmd:wp.array2d(dtype=float),last:wp.array2d(dtype=float),count:wp.array2d(dtype=int),
        trace:wp.array3d(dtype=float)):
    w=wp.tid()
    if active[w]==0:
        return
    s=seat[w]
    mode=w//n
    fresh=_new_frame(ticks[w])
    visible=cars[w,s,6]>0.5
    if fresh:
        if visible:
            last[w,0]=float(t+1)
            for j in range(4):
                last[w,1+j]=cars[w,s,2+j]
            count[w,1]+=1
        else:
            count[w,1]=0
    elif visible:
        count[w,2]+=1
    if stock[w,0]==count[w,0]:
        return
    count[w,0]+=1
    k=phase[w,s]
    if last[w,0]<0.5 or k<0 or k>=6 or count[w,0]!=stock[w,0]:
        count[w,3]=1
        return
    age=int(float(t+1)-last[w,0])
    me=wp.vec2(cars[w,s,0],cars[w,s,1])
    anchor=wp.vec2(last[w,1],last[w,2])
    vel=wp.vec2(last[w,3],last[w,4])
    delta=wp.vec2(route[w,s,k,0],route[w,s,k,1])-me
    dist=wp.length(delta)
    unit=delta/wp.max(dist,0.1)
    speed=wp.min(650.0,wp.min(dist/0.15,wp.sqrt(3600.0*wp.max(1.0,dist-10.0))))
    tau=wp.min(0.28,dist/wp.max(speed,0.1))
    direct=unit*speed
    d=direct*tau
    # Modes 3..7 are parallel counterfactuals, always logged on the stock
    # trajectory as well. The first two policies never consult this mask.
    bits=int(0)
    if age>=3:
        bits+=1
    if age<=3 and not intersect(me-anchor,d,328.0):
        bits+=2
    if age<=3:
        predicted=anchor+vel*(0.15*float(age))
        off=me-predicted
        if not intersect(off,d,328.0):
            bits+=4
        if not swept(off,d,vel,tau,328.0):
            bits+=8
        if age<=2 and not intersect(off,d,362.0) and not swept(off,d,vel,tau,362.0) and not intersect(me-anchor,d,362.0):
            bits+=16
    action=int(0)
    if mode==1 and not visible and t>8:
        action=1
    if mode>=3:
        if (bits & (1 << (mode-3)))!=0:
            action=2
    if action==1:
        cmd[w,2*s]=0.0
        cmd[w,2*s+1]=0.0
    if action==2:
        cmd[w,2*s]=direct[0]*0.001
        cmd[w,2*s+1]=direct[1]*0.001
    if w<n:
        trace[w,t,0]=float(age+1)
        trace[w,t,1]=cars[w,s,6]
        trace[w,t,2]=kin[w,s,4]
        trace[w,t,3]=float(bits)
        trace[w,t,4]=tau
        for j in range(2):
            trace[w,t,5+j]=me[j]
            trace[w,t,7+j]=kin[w,s,j]
            trace[w,t,9+j]=anchor[j]
            trace[w,t,11+j]=vel[j]
            trace[w,t,13+j]=direct[j]
    if action!=0:
        if count[w,4]==0:
            count[w,5]=t+1
        count[w,4]+=1
