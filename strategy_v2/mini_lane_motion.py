"""Regulation-time WHEELTEC D sampling with the existing guarded 294 mm solver."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np


def clocks(seeds,domain,zero=False):
    from strategy_v2 import mini_gmr as g
    result={}
    for seed in seeds:
        if seed in result:
            continue
        tick=g.phase(g.SEEDS[domain]+int(seed)%60)
        # Two independent 400-decision latency tapes, one continuous phase.
        dur=np.concatenate([g.costs(int(seed)+i) for i in (0,1000000)])
        arrival=(g.timeline(dur,*tick,True)+4999)//5000
        phase=((tick[1]+4999)//5000)%2
        if len(arrival)!=800 or (arrival>=30).any() or (arrival%2!=phase).any():
            raise ValueError("bad serial timeline")
        result[seed]=[2 if zero else 1,phase,*arrival]
    return np.array([result[s] for s in seeds],np.int32)


@contextmanager
def motor(g,table):
    import warp as wp
    from strategy_v2 import mini_gmr_kernels as k
    from strategy_v2.mini_dispatch_gpu import check_resources
    a=g.arena
    if a.golden or a.max_control_steps!=800 or table.shape!=(a.n,802):
        raise ValueError("expected regular period")
    original=a.step
    capture=wp.capture_launch
    side=wp.from_torch(g.side.int().contiguous())
    arrivals=wp.array(table,dtype=int,device=a.dev)
    counts=wp.zeros((a.n,9),dtype=int,device=a.dev)
    args=[1,side,a.active,arrivals,a.dr_delay,a.dr_params,a.cmd,a._cmd_exec,
          wp.zeros((a.n,8),dtype=float,device=a.dev),counts,a.foul_counts,
          wp.zeros((a.n,2),dtype=float,device=a.dev)]
    observe=[side,a.active,a.flags,a.data.qpos,a.data.qvel,a._cmd_exec,counts]
    substep=0

    def integrate(graph):
        nonlocal substep
        if graph is not a._graph or substep>=30:
            raise RuntimeError("unexpected solver")
        wp.launch(k.apply,a.n,[a._controls,substep,*args],device=a.dev)
        capture(graph)
        wp.launch(k.observe,a.n,observe,device=a.dev)
        substep+=1

    def step():
        nonlocal substep
        if a._controls%32==0:
            wp.synchronize_device(a.dev)
            check_resources()
        substep=0
        with patch.object(wp,"capture_launch",integrate):
            original()
        if substep!=30:
            raise RuntimeError("missed sampled substep")

    # The original serializer and optional policy consume this local override.
    with patch.object(a,"step",step):
        yield counts
