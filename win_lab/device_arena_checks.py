"""Run referee and observation assertions in CUDA kernels; export one status word."""
import warp as wp
from win_lab.device_arena import DeviceArena, _fov, _blocked, _finish, _referee, _settled
from win_lab.warp_match import _goals


@wp.kernel(enable_backward=False)
def _layout_check(q:wp.array2d(dtype=float),colors:wp.array2d(dtype=int),
                  values:wp.array2d(dtype=int),out:wp.array(dtype=int)):
    w = wp.tid()
    red = int(0)
    red_value = int(0)
    white_value = int(0)
    for i in range(32):
        k = 4+3*i
        x = q[w,k]
        y = q[w,k+1]
        if x<1.23349 or x>1.76651 or y<0.73349 or y>1.26651:
            wp.atomic_or(out,0,1)
        for j in range(i):
            z = 4+3*j
            if wp.length(wp.vec2(x-q[w,z],y-q[w,z+1]))<0.066999:
                wp.atomic_or(out,0,1)
        if colors[w,i]==1:
            red += 1
            red_value += values[w,i]
        else:
            white_value += values[w,i]
        if w==1 and (x!=q[0,k] or y!=q[0,k+1] or colors[w,i]!=colors[0,i] or
                     values[w,i]!=values[0,i]):
            wp.atomic_or(out,0,2)
    if red!=16 or red_value!=45 or white_value!=45:
        wp.atomic_or(out,0,1)
    eye = wp.vec2(200.0,700.0)
    if (not _fov(eye,wp.vec2(800.0,700.0)) or _fov(eye,wp.vec2(1200.0,1700.0)) or
            not _blocked(eye,wp.vec2(1200.0,700.0),wp.vec2(700.0,700.0)) or
            _blocked(eye,wp.vec2(1200.0,700.0),wp.vec2(700.0,1000.0))):
        wp.atomic_or(out,0,4)


@wp.kernel(enable_backward=False)
def _place(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),colors:wp.array2d(dtype=int),
           cmd:wp.array2d(dtype=float)):
    w=wp.tid()
    # Rows 0/1/2/3: red score / both score / red tangency / wrong-colored goal.
    red=int(0)
    white=int(0)
    for i in range(32):
        k=4+3*i
        if colors[w,i]==1 and red==0:
            x=float(0.2)
            if w==2:
                x=0.0335
            if w==3:
                x=2.8
            q[w,k]=x
            q[w,k+1]=1.0
            red=1
        if colors[w,i]==2 and white==0 and w==1:
            q[w,k]=2.8
            q[w,k+1]=1.0
            white=1
    q[w,0]=0.55
    q[w,1]=0.8
    q[w,2]=0.85
    q[w,3]=0.8
    cmd[w,0]=0.2
    cmd[w,2]=-0.2
    v[w,4]=0.02


@wp.kernel(enable_backward=False)
def _inspect(mask:wp.array(dtype=int),winner:wp.array(dtype=int),t:wp.array(dtype=float),
             stats:wp.array2d(dtype=int),q:wp.array2d(dtype=float),out:wp.array(dtype=int),
             stage:int):
    w=wp.tid()
    if stage==0 and (stats[w,2]!=0 or stats[w,0]!=1 or q[w,0]!=0.2 or q[w,2]!=2.8):
        wp.atomic_or(out,0,8)
    if stage==1:
        expected=int(0)
        if w==0:
            expected=1
        if w==1:
            expected=3
        if (mask[w]!=expected or (expected!=0 and t[w]!=0.005) or
                (w==0 and winner[w]!=0) or (w>0 and winner[w]!=-1) or stats[w,2]!=1):
            wp.atomic_or(out,0,16)


def check():
    a=DeviceArena([71101,71101,71102,71103],golden=True)
    dev=a.dev
    err=wp.zeros(1,dtype=int,device=dev)
    d=a.data
    q,v=d.qpos,d.qvel
    wp.launch(_layout_check,4,[q,a._colors,a._values,err],device=dev)
    a.observe()
    wp.launch(_place,4,[q,v,a._colors,a.cmd],device=dev)
    # No golden flag until we explicitly check it. Only vehicles reset on the 17th stall tick.
    for _ in range(17):
        wp.launch(_referee,4,[q,v,a.cmd,a.flags,a.active,a.stall,a.stats,a.ticks,12000,
                              a.q0,a.health],device=dev)
    def settle():
        wp.launch(_settled,4,[q,v,a._colors,a._values,a.stats,a.ticks,a.score,
                              a.last_speed,a.settled_q,a.health],device=dev)
    settle()
    wp.launch(_inspect,4,[a.flags,a.winner,a.event_time,a.stats,q,err,0],device=dev)
    v.zero_()
    wp.launch(_goals,4,[q,v,a._colors,a._gold,a.flags,a.ticks,
                        a.event_time,a._event_q,a._event_v],device=dev)
    settle()
    wp.launch(_finish,4,[1,a.flags,a.stats,a.score,a.health,a.peaks,d.overflow,a._iteration_flags,
                         768,a.winner,a.valid],device=dev)
    wp.launch(_inspect,4,[a.flags,a.winner,a.event_time,a.stats,q,err,1],device=dev)
    word=err.numpy().tolist()[0]
    print("CUDA layout, paired board, optics, jam, stable score and golden-goal checks:",word)
    if word:
        raise RuntimeError(f"CUDA assertion bitmask {word}")


if __name__=="__main__":
    check()
