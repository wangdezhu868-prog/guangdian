"""Offline alternatives at the *same* stock obstacle event, after skills.execute."""
import warp as wp
from strategy_v2.skills import _seg_blocked_car,_axis_vec


@wp.func
def entry_seconds(off:wp.vec2,velocity:wp.vec2):
    # Only called on segments already intersecting the reference 328 mm box.
    # Constant heading, static obstacle estimate. Closed-form slab entry time.
    near=float(0.0)
    for k in range(2):
        if wp.abs(velocity[k])>0.00001:
            a=(-328.0-off[k])/velocity[k]
            b=(328.0-off[k])/velocity[k]
            near=wp.max(near,wp.min(a,b))
    return near


@wp.kernel(enable_backward=False)
def on_obstacle(t:int,n:int,seat:wp.array(dtype=int),cars:wp.array3d(dtype=float),
                kin:wp.array3d(dtype=float),ticks:wp.array(dtype=int),active:wp.array(dtype=int),
                mask:wp.array2d(dtype=int),skill:wp.array2d(dtype=int),phase:wp.array2d(dtype=int),
                route:wp.array4d(dtype=float),meta:wp.array3d(dtype=float),
                cmd:wp.array2d(dtype=float),log:wp.array2d(dtype=int)):
    w=wp.tid()
    side=seat[w]
    mode=(w//n)%4
    k=phase[w,side]
    if active[w]==0 or mask[w,side]==0 or skill[w,side]<0 or k>=6:
        return
    if kin[w,side,0]<0.0 or kin[w,side,4]>=1.5:
        return
    me=wp.vec2(cars[w,side,0],cars[w,side,1])
    opp=wp.vec2(kin[w,side,0],kin[w,side,1])
    delta=wp.vec2(route[w,side,k,0],route[w,side,k,1])-me
    dist=wp.length(delta)
    unit=delta/wp.max(dist,0.1)
    speed=wp.min(650.0,wp.min(dist/0.15,wp.sqrt(3600.0*wp.max(1.0,dist-10.0))))
    ahead=me+unit*wp.min(dist,speed*0.28)
    if not _seg_blocked_car(me,ahead,opp,328.0) or wp.length(ahead-opp)>=wp.length(me-opp):
        return

    # Validate the old action at EVERY changed event. Preserve its original replan
    # deadline in the two Nav2 equivalents. Never suppress the obstacle detector.
    off=me-opp
    axis=wp.where(wp.abs(off[0])>wp.abs(off[1]),1,0)
    sign=wp.where(off[axis]>=0.0,1.0,-1.0)
    if wp.abs(off[axis])<10.0:
        sign=wp.where(side==0,1.0,-1.0)
    span=wp.where(axis==0,3000.0,2000.0)
    pos=wp.clamp(me[axis]+sign*270.0,150.0,span-150.0)
    if wp.abs(pos-me[axis])<50.0:
        axis=1-axis
        span=wp.where(axis==0,3000.0,2000.0)
        pos=wp.clamp(me[axis]+wp.where(off[axis]>=0.0,1.0,-1.0)*240.0,150.0,span-150.0)
    d=_axis_vec(pos,me[1-axis],axis)-me
    expected=d/wp.max(wp.length(d),1.0)*wp.min(380.0,wp.length(d)/0.15)*0.001
    j=side*2
    if wp.length(expected-wp.vec2(cmd[w,j],cmd[w,j+1]))>1.e-5:
        log[w,4]=1
        return
    if log[w,0]==0:
        log[w,1]=t
        log[w,2]=skill[w,side]
        log[w,3]=wp.where(cars[w,side,6]>.5,1,0)
    log[w,0]+=1
    if mode==1:
        cmd[w,j]=0.0
        cmd[w,j+1]=0.0
    elif mode==2:
        # Nav2 CollisionMonitor::processApproach, time-to-boundary / horizon.
        v=unit*speed
        ratio=wp.clamp(entry_seconds(off,v)/0.28,0.0,1.0)
        cmd[w,j]=v[0]*ratio*0.001
        cmd[w,j+1]=v[1]*ratio*0.001
    elif mode==3:
        # Retain the original sidestep. Refresh the selected route on the next
        # execution tick from current state, with no additional network pass.
        meta[w,side,1]=wp.min(meta[w,side,1],float(ticks[w])*0.005)
