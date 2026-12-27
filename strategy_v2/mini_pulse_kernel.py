"""Only change the self input to the frozen GMR physics. No direct position edits."""
import warp as wp
from strategy_v2.mini_gmr_kernels import smooth_axis
from strategy_v2.mini_pulse import HOLD


@wp.kernel(enable_backward=False)
def apply(t:int,k:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),
          table:wp.array2d(dtype=int),refs:wp.array2d(dtype=int),delay:wp.array(dtype=int),
          dr:wp.array2d(dtype=float),cmd:wp.array2d(dtype=float),out:wp.array2d(dtype=float),
          buf:wp.array2d(dtype=float),counts:wp.array2d(dtype=int),foul:wp.array3d(dtype=int)):
    w=wp.tid()
    s=seat[w]
    j=s*2
    if active[w]==0:
        out[w,j]=0.
        out[w,j+1]=0.
        return
    if k==0:
        if counts[w,0]!=foul[w,s,2]:
            for r in range(12):
                buf[w,r]=0.
            counts[w,0]=foul[w,s,2]
            counts[w,4]=0
        # Current, previous, and previous-previous decisions are sufficient for
        # a periodic check and the optional one-control transport delay.
        for a in range(2):
            buf[w,4+a]=buf[w,2+a]
            buf[w,2+a]=buf[w,a]
            buf[w,a]=cmd[w,j+a]
    step=t*30+k
    idx=step-30*delay[w]
    code=int(HOLD)
    if idx>=0:
        code=table[refs[w,0],idx]
    # Keep the already applied post-cap vector between MCU samples, even when
    # the old simulator has overwritten _cmd_exec at the decision boundary.
    if code==HOLD or code==0:
        out[w,j]=buf[w,10]
        out[w,j+1]=buf[w,11]
        return
    age=t+1-wp.abs(code)
    if age<0 or age>2:
        counts[w,14]=1
        return
    turn=int(0)
    nonzero=int(0)
    for a in range(2):
        v=buf[w,2*age+a]
        if v!=0.:
            nonzero=1
        request=wp.where(code<0,0.,v)
        target=request
        if request*buf[w,6+a]<0.:
            turn=1
            if refs[w,1]!=0:
                target=0.
        buf[w,6+a]=request
        buf[w,8+a]=smooth_axis(buf[w,8+a],target)
    if counts[w,7]==0:
        # Count only through the first goal. Subsequent substeps of the same
        # control still run to preserve the original referee.
        counts[w,1]+=turn
        if wp.abs(code)!=counts[w,9]:
            counts[w,6]+=1
            counts[w,9]=wp.abs(code)
        if code<0:
            counts[w,10]+=1
            counts[w,11]+=nonzero
            if counts[w,12]==0:
                counts[w,12]=step+1
            if nonzero!=0 and counts[w,13]==0:
                counts[w,13]=step+1
    req=wp.vec2(buf[w,8],buf[w,9])
    vmax=dr[w,1]
    lat=vmax*dr[w,2]
    req=wp.vec2(req[0],wp.clamp(req[1],-lat,lat))
    req=req*wp.min(1.0,vmax/wp.max(wp.length(req),1.0e-8))
    for a in range(2):
        out[w,j+a]=req[a]
        buf[w,10+a]=req[a]


@wp.kernel(enable_backward=False)
def prefix(step:int,seat:wp.array(dtype=int),active:wp.array(dtype=int),refs:wp.array2d(dtype=int),
           q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),cmd:wp.array2d(dtype=float),
           out:wp.array2d(dtype=float),buf:wp.array2d(dtype=float),counts:wp.array2d(dtype=int),
           record:wp.array2d(dtype=int)):
    w=wp.tid()
    r=refs[w,2]
    if w==r or record[w,2]!=0:
        return
    if active[w]!=active[r] or counts[w,7]!=counts[r,7]:
        record[w,3]=1
    if active[w]==0 or counts[w,7]!=0:
        return
    j=seat[w]*2
    if step%30==0:
        for a in range(4):
            if cmd[w,a]!=cmd[r,a]:
                record[w,3]=2
    for a in range(q.shape[1]):
        if q[w,a]!=q[r,a]:
            record[w,3]=3
    for a in range(v.shape[1]):
        if v[w,a]!=v[r,a]:
            record[w,3]=4
    for a in range(2):
        if out[w,2-j+a]!=out[r,2-j+a]:
            record[w,3]=5
        if buf[w,6+a]!=buf[r,6+a] and record[w,0]==0:
            record[w,0]=step+1
        if buf[w,8+a]!=buf[r,8+a] and record[w,1]==0:
            record[w,1]=step+1
        if out[w,j+a]!=out[r,j+a] and record[w,2]==0:
            record[w,2]=step+1
