"""CUDA equivalence and host-submission timing for 30-step graph alternatives."""
import argparse
from time import perf_counter, process_time
import warp as wp
from win_lab.device_arena import DeviceArena


@wp.kernel(enable_backward=False)
def _countdown(remaining:wp.array(dtype=int)):
    remaining[0] -= 1


@wp.kernel(enable_backward=False)
def _set_cmd(command:wp.array2d(dtype=float)):
    w = wp.tid()
    command[w,0] = 0.46
    command[w,1] = -0.27
    command[w,2] = -0.46
    command[w,3] = 0.27


@wp.kernel(enable_backward=False)
def _compare(q:wp.array2d(dtype=float),r:wp.array2d(dtype=float),out:wp.array(dtype=float)):
    w,k = wp.tid()
    dim = int(0)
    if k>=4 and (k-4)%3==2:
        dim = 1
    wp.atomic_max(out,dim,wp.abs(q[w,k]-r[w,k]))


def build(a,kind):
    if kind=="unroll":
        with wp.ScopedCapture(device=a.dev) as c:
            for _ in range(30):
                a._physics()
        return c.graph
    condition = wp.zeros(1,dtype=int,device=a.dev)
    def body():
        a._physics()
        wp.launch(_countdown,1,[condition],device=a.dev)
    with wp.ScopedCapture(device=a.dev) as c:
        condition.fill_(30)
        wp.capture_while(condition,body)
    return c.graph


def measure(a,graph,cycles):
    wp.launch(_set_cmd,a.n,[a.cmd],device=a.dev)
    wp.synchronize_device(a.dev)
    wall=perf_counter()
    cpu=process_time()
    for _ in range(cycles):
        if graph is None:
            for _ in range(30):
                wp.capture_launch(a._graph)
        else:
            wp.capture_launch(graph)
    submit=perf_counter()-wall
    consumed=process_time()-cpu
    wp.synchronize_device(a.dev)
    return dict(wall=perf_counter()-wall,submit_wall=submit,submit_cpu=consumed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["unroll","while","single"])
    p.add_argument("--cycles",type=int,default=40)
    args=p.parse_args()
    simple=DeviceArena([73101,73102])
    grouped=DeviceArena([73101,73102])
    wp.capture_launch(simple._graph)
    wp.capture_launch(grouped._graph)
    wp.synchronize_device(simple.dev)
    graph=build(grouped,args.kind) if args.kind!="single" else None
    simple_rate=measure(simple,None,args.cycles)
    grouped_rate=measure(grouped,graph,args.cycles)
    diff=wp.zeros(2,dtype=float,device=simple.dev)
    wp.launch(_compare,(simple.n,100),[simple.data.qpos,grouped.data.qpos,diff],device=simple.dev)
    print("single",simple_rate,"grouped",grouped_rate,"max_xy_m_and_yaw_rad",diff.numpy().tolist(),
          "ticks",simple.ticks.numpy().tolist(),grouped.ticks.numpy().tolist(),flush=True)


if __name__=="__main__":
    main()
