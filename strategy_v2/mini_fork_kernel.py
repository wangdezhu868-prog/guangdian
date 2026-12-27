"""Re-score the actually committed strip and compare two executable commands."""
import warp as wp

from strategy_v2.skills import _axis_vec, _in_goal_mm


@wp.func
def goal_age(w: int, side: int, path: wp.array4d(dtype=float), tracks: wp.array4d(dtype=float)):
    # Same strip, packing, and own-value test as skill 10. A minimum age is
    # reported only if the combined gold_hits would pass its 0.25 threshold.
    start = wp.vec2(path[w,side,2,0],path[w,side,2,1])
    end = wp.vec2(path[w,side,3,0],path[w,side,3,1])
    axis = wp.where(start[1] == end[1],0,1)
    youngest = float(100.)
    hits = float(0.)
    if start[1-axis] == end[1-axis] and start[axis] != end[axis]:
        sign = wp.where(end[axis] > start[axis],1.,-1.)
        rear = sign*start[axis]+215.
        length = wp.where(axis == 0,3000.,2000.)
        for j in range(32):
            age = tracks[w,side,j,4]
            cf = tracks[w,side,j,5]
            if age < 0. or cf < .14:
                continue
            p = wp.vec2(tracks[w,side,j,0],tracks[w,side,j,1])
            lat = wp.abs(p[1-axis]-start[1-axis])
            u = sign*p[axis]
            if lat > 180. or u < sign*start[axis]+145. or u > sign*end[axis]+183.5:
                continue
            edge = wp.clamp((183.-lat)/36.,.2,1.)*cf
            if tracks[w,side,j,7]*edge <= .30 or _in_goal_mm(p,side):
                continue
            packed = wp.clamp((u-rear)*.20,0.,115.)
            dest = wp.clamp(end[axis]+sign*(183.5+packed),33.5,length-33.5)
            if _in_goal_mm(_axis_vec(dest,p[1-axis],axis),side):
                hits += edge
                youngest = wp.min(youngest,age)
    return wp.where(hits >= .25,youngest,100.)


@wp.kernel(enable_backward=False)
def select(t:int, n:int, seat:wp.array(dtype=int), tracks:wp.array4d(dtype=float),
           old:wp.array4d(dtype=float), proposal_path:wp.array4d(dtype=float),
           phase:wp.array2d(dtype=int), next_phase:wp.array2d(dtype=int),
           wire:wp.array3d(dtype=float), do_switch:wp.array2d(dtype=int),
           stats:wp.array2d(dtype=int), trace:wp.array3d(dtype=float)):
    w = wp.tid()
    s = seat[w]
    if (int(trace[w,t,14]) & 4) == 0:
        return
    # The original pre-push "now" intervention remains an exact control.
    bits = int(4)
    k = phase[w,s]
    pp = int(trace[w,t,3])
    h = float(100.)
    if pp == 3:
        h = goal_age(w,s,old,tracks)
    b = goal_age(w,s,proposal_path,tracks)
    turn = int(0)
    for j in range(2):
        for i in range(3):
            trace[w,t,22+2*i+j] = wire[w,i,j]
        if wire[w,0,j]*wire[w,2,j] < 0.:
            turn = 1
    if pp == 3 and k < pp and b < 100.:
        if h >= 100.:
            bits = bits | 8
            if t > 8:
                bits = bits | 2
            if turn == 0:
                bits = bits | 64
        if b <= .30 and h > .30:
            bits = bits | 16
        if turn == 0:
            bits = bits | 32
        if h < 100.:
            bits = bits | 128
    trace[w,t,18] = h
    trace[w,t,19] = b
    trace[w,t,20] = float(k)
    trace[w,t,21] = float(next_phase[w,s])
    trace[w,t,28] = float(bits)
    if (bits & (1 << (w//n))) != 0:
        do_switch[w,s] = 1
        stats[w,5] += 1
        if stats[w,6] == 0:
            stats[w,6] = t+1


@wp.kernel(enable_backward=False)
def shadow_switch(t:int, seat:wp.array(dtype=int), trace:wp.array3d(dtype=float),
                  do_switch:wp.array2d(dtype=int)):
    w = wp.tid()
    if (int(trace[w,t,14]) & 4) != 0:
        do_switch[w,seat[w]] = 1
