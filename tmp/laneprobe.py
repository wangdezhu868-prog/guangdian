from argparse import Namespace
from strategy_v2.mini_dispatch_gpu import check_resources
print(check_resources(startup=True))
import torch,warp as wp
import numpy as np
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.cuda.set_per_process_memory_fraction(.42)
from strategy_v2.stable294_guarded import install,guard_layout
install()
from strategy_v2.mini_whole import runner_type,ROLES
from strategy_v2.mini_lane_motion import motor,clocks
from strategy_v2.mini_motion import translated

@torch.no_grad()
def trial():
    args=Namespace(seed=92650000,layouts=12,name="noise",dr=True)
    g=runner_type()(len(ROLES)*24,shared_localization=True)
    a=g.arena
    guard_layout(a)
    print(check_resources())
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,[("read",r) for r in ROLES],external=True)
        g.start(args.layouts)
        slots=(g.idx,g.side)
        own=wp.to_torch(a.cmd).view(a.n,2,2)
        buf=[]
        with motor(g,clocks(a.seeds.numpy(),"noise")) as counts:
            step=a.step
            def preview():
                v,bad=translated(own[slots],.65)
                own[slots]=v
                if g.t==0 or (g.t*3)//4!=((g.t-1)*3)//4:
                    car=wp.to_torch(a.cars_v2)[slots]
                    det=wp.to_torch(a.detections)[slots]
                    buf.append(torch.cat([torch.full_like(car[:,:1],g.t),car,v,det.view(a.n,-1)],1))
                return step()
            a.step=preview
            for t in range(200):
                g.tick(t)
            print(counts.numpy()[:2])
        data=torch.stack(buf,0).cpu().numpy()
        np.save("tmp/laneprobe.npy",data)
        print(data.shape)
trial()
