"""Isolate drift on repeated 480-world GPU simulations from a fixed t=24 snapshot."""
from time import perf_counter
import json,sys
import numpy as np
from strategy_v2.stable294 import install,config,sha,OUT
def go(masks):
    import torch,warp as wp
    from strategy_v2.g12_gpu import G12
    from strategy_v2.arena_v2 import ArenaV2
    from strategy_v2.mini_geometry import install as mini
    import strategy_v2.g9_gpu as backend
    from strategy_v2.g12_plan import DR
    backend.DR=DR
    mini()
    import mujoco
    import strategy_v2.arena_v2 as arena
    factory=arena.field_mjcf
    def dense():return factory().replace('<option timestep=','<option jacobian="dense" timestep=')
    arena.field_mjcf=dense
    g=G12(480,shared_localization=True)
    a=g.arena
    assert not a.sim.is_sparse
    print("device",torch.cuda.get_device_name(),flush=True)
    with torch.no_grad(),torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.prepare(30710000,True)
        g.start_tick=-1;g.states={};g.extra={}
        for t in range(24):g.tick(t)
        snap=g.checkpoint()
        g.start_tick=24
        g.prior=g.truth()
        g.fork_x=None
        def trace():
            g.restore(24,snap)
            tracks=[];cmd=[];armed=[]
            for t in range(24,101):
                g.tick(t)
                tracks.append(wp.to_torch(a.data.qpos).clone())
                cmd.append(wp.to_torch(a._cmd_exec).clone())
                armed.append(wp.to_torch(a.active).clone())
            return [torch.stack(v,1).cpu().numpy() for v in (tracks,cmd,armed)]
        def delta(v,w):
            changes=(v!=w).reshape(480,77,-1).any(2)
            rows=changes.any(1)
            where=changes[rows].argmax(1)
            assert np.isfinite(v).all() and np.isfinite(w).all()
            return dict(n=int(rows.sum()),first=int(where.min()+24) if len(where) else None,
                  at24=int(changes[:,0].sum()),peak=float(abs(v.astype(float)-w.astype(float)).max()))
        for mask in masks:
            print("running",mask,flush=True)
            start=perf_counter()
            g.restore(24,snap)
            a.sim.opt.deterministic=mask
            with wp.ScopedCapture(device=a.dev) as cap:a._physics()
            a._graph=cap.graph
            t0=perf_counter()
            traces=[]
            for _ in range(3):traces.append(trace())
            e=[]
            for t in traces[1:]:
                row={k:delta(x,y) for k,x,y in zip(("qpos_post","cmd","active"),traces[0],t)}
                e.append(row)
            record=dict(model=config(mask),seed=30710000,random=True,gpu=torch.cuda.get_device_name(),steps=[24,100],worlds=480,
                        code=sha(__file__),capture=t0-start,seconds=perf_counter()-t0,comparisons=e)
            out=OUT/"isolate_dense"/(str(mask)+".json")
            out.parent.mkdir(exist_ok=True,parents=True)
            out.write_text(json.dumps(record,indent=2),"utf8")
            print(mask,e,record["seconds"],flush=True)
if __name__=="__main__":go(list(map(int,sys.argv[1:])))
