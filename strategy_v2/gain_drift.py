"""Probe drift in logically identical worlds before choosing a solver configuration."""
import argparse,json
from time import monotonic
import torch
import warp as wp
import mujoco_warp as mjw
from strategy_v2.gain_arena import Match,OUT,RIVALS,save

@torch.no_grad()
def run(mode,layouts,ticks,opponents=8,solver="newton"):
    if layouts<1 or ticks<1:
        raise ValueError("layouts and ticks must be positive")
    pairs=[(a,k) for a in ("read","repeat") for k in RIVALS[:opponents]]
    args=argparse.Namespace(name=mode,seed=16560000,layouts=layouts,dr=True)
    n=layouts*2*len(pairs)
    t=monotonic()
    g=Match(n,shared_localization=True)
    opt={"all":mjw.DeterminismType.ALL,"sort":mjw.DeterminismType.CONTACTS|mjw.DeterminismType.CONSTRAINT,"none":mjw.DeterminismType.NONE}[mode]
    if solver=="cg":
        g.arena.sim.opt.solver=mjw.SolverType.CG
    if opt or solver=="cg":
        g.arena.sim.opt.deterministic=int(opt)
        with wp.ScopedCapture(device=g.arena.dev) as capture:g.arena._physics()
        g.arena._graph=capture.graph
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.setup(args,pairs,True)
        trace=torch.zeros((ticks,n//2,4),device="cuda")
        def compare(z):return (z[:n//2]-z[n//2:]).abs().reshape(n//2,-1).amax(1)
        assert not compare(wp.to_torch(g.arena.data.qpos)).any()
        t0=monotonic()
        for i in range(ticks):
            g.tick(i)
            trace[i,:,0]=compare(wp.to_torch(g.arena.data.qpos))
            trace[i,:,1]=compare(wp.to_torch(g.arena.cmd))
            trace[i,:,2]=compare(g.state[g.player])
            trace[i,:,3]=compare(wp.to_torch(g.arena.live_score))
            if i in (0,9,49,99,199,ticks-1):
                torch.cuda.synchronize()
                print(mode,n,i+1,round(monotonic()-t0,2),trace[:i+1].amax(0).ne(0).sum(0).tolist(),flush=True)
        t1=monotonic()
        d=trace.cpu()
        initial=[int(v[0,0])+1 if len(v) else None for v in ((d[:,:,i].amax(1)>0).nonzero() for i in range(4))]
        out=dict(worlds=n,ticks=ticks,mode=mode,flags=int(opt),seconds=t1-t0,total=t1-t,
                 opponents=RIVALS[:opponents],solver=solver,layouts=layouts,
                 first_different_tick=initial,different=d.amax(0).ne(0).sum(0).tolist(),
                 max_diff=d.amax((0,1)).tolist(),over_time=d.ne(0).sum(1).tolist())
        prefix=("probe_cg_" if solver=="cg" else "probe_")
        target=OUT/(prefix+mode+"_"+str(n)+"_"+str(ticks)+".json")
        # Retain the original measurements even on an exact repeat. World
        # count alone cannot distinguish multiple opponent/layout mixes.
        if target.exists():
            trial=1
            while True:
                candidate=target.with_name(f"{target.stem}_l{layouts}_o{opponents}_run{trial}.json")
                if not candidate.exists():
                    target=candidate
                    break
                trial+=1
        save(target,out)
        print("written",target)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["none","sort","all"])
    p.add_argument("--layouts",type=int)
    p.add_argument("--ticks",type=int)
    p.add_argument("--opponents",type=int,choices=range(1,9))
    p.add_argument("--solver",choices=("newton","cg"),default="newton")
    a=p.parse_args()
    # ALL has substantially larger reduction buffers on Warp 1.17.0.
    small=a.mode=="all"
    run(a.mode,a.layouts if a.layouts is not None else (1 if small else 2),
        a.ticks if a.ticks is not None else (50 if small else 200),
        a.opponents if a.opponents is not None else (1 if small else 8),a.solver)
