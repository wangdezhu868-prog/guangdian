"""Additional directional limits after the existing 294 mm drive, before the physics step."""
import warp as wp


@wp.kernel(enable_backward=False)
def constrain(vel:wp.array2d(dtype=float),force:wp.array2d(dtype=float),dr:wp.array2d(dtype=float),
              cfg:wp.array2d(dtype=int),log:wp.array2d(dtype=int)):
    w=wp.tid()
    if log[w,1]!=0:
        return
    seat=cfg[w,0]
    mode=cfg[w,1]
    ref=cfg[w,2]
    j=2*seat
    tick=log[w,0]
    log[w,0]=tick+1
    if mode==0:
        return
    if log[w,3]==0:
        # The reference rows never write their force array. Compare before the first clip.
        for i in range(4):
            if vel[w,i]!=vel[ref,i] or force[w,i]!=force[ref,i]:
                log[w,2]=1
    for axis in range(2):
        f=force[w,j+axis]
        local=wp.where(axis==seat,f,-f)
        direction=2*axis+wp.where(local>0.0,1,2)
        brake=vel[w,j+axis]*f<0.0
        if (brake and (mode==5 or mode==direction)) or (not brake and mode==6):
            cap=1.8*dr[w,3]*0.8
            if axis==1:
                cap=cap*dr[w,2]
            limit=cap*1.8
            if wp.abs(f)>limit:
                force[w,j+axis]=wp.clamp(f,-limit,limit)
                if log[w,3]==0:
                    log[w,3]=tick+1
                log[w,3+direction]+=1


@wp.kernel(enable_backward=False)
def finish(flags:wp.array(dtype=int),log:wp.array2d(dtype=int)):
    w=wp.tid()
    if flags[w]!=0:
        log[w,1]=1
