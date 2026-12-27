"""Matched full-host-clock experiment. Existing push PPO, no extra route switching."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from strategy_v2 import mini_gmr_gpu as base
from strategy_v2 import mini_pulse as p
from strategy_v2.mini_pulse import ROOT,ARMS,SEEDS,TIMING,REFERENCE,batches,layout,read,digest

def delivery(tables,a,ids,seats,arms,n):
    import warp as wp
    from strategy_v2 import arena_v2 as ar
    from strategy_v2 import mini_gmr_kernels as kern
    from strategy_v2 import mini_pulse_kernel as pulse
    table,refs=tables
    if ar.SUBSTEPS!=30 or ar.DT!=.005 or n*len(arms)!=a.n or table.shape[1]!=12000 or refs.shape!=(a.n,3):
        raise ValueError("unexpected layout or integration interval")
    side=wp.from_torch(seats.int().contiguous())
    profile=wp.array(table,dtype=int,device=a.dev)
    index=wp.array(refs,dtype=int,device=a.dev)
    memory=wp.zeros((a.n,12),dtype=float,device=a.dev)
    counts=wp.zeros((a.n,15),dtype=int,device=a.dev)
    diff=wp.zeros((a.n,4),dtype=int,device=a.dev)
    d=a.data
    args=[side,a.active,profile,index,a.dr_delay,a.dr_params,a.cmd,a._cmd_exec,
          memory,counts,a.foul_counts]
    state=[side,a.active,index,d.qpos,d.qvel,a.cmd,a._cmd_exec,memory,counts,diff]
    observe=[side,a.active,a.flags,d.qpos,d.qvel,a._cmd_exec,counts]

    def step():
        t=a._controls
        if a._ended or t>=a.max_control_steps:
            raise RuntimeError("period ended")
        if t%32==0:
            wp.synchronize_device(a.dev)
            base.check_resources()
        wp.launch(ar._limit_and_delay_cmd,(a.n,2),
                  [a.cmd,a._cmd_prev,a._cmd_exec,a.active,a.dr_params,a.dr_delay,a.health],device=a.dev)
        for k in range(30):
            wp.launch(pulse.apply,a.n,[t,k,*args],device=a.dev)
            wp.launch(pulse.prefix,a.n,[t*30+k,*state],device=a.dev)
            wp.capture_launch(a._graph)
            wp.launch(kern.observe,a.n,observe,device=a.dev)
        wp.launch(ar._referee_v2,a.n,
                  [d.qpos,d.qvel,a._cmd_exec,a.flags,a.active,a.stall,a.stats,a.ticks,
                   a.max_control_steps*ar.SUBSTEPS,a.q0,a.health,a._pin_streak,a.foul_counts,
                   a.step_foul_penalty,a.live_score,a._event_q,a._colors,a._values],device=a.dev)
        a._controls+=1
    step.diff=diff
    step.counts=counts
    return step



def run(runner,planes,domain,group,table):
    import warp as wp
    from strategy_v2.mini_plan_warp import plans
    from strategy_v2.mini_commit_kernel import insert
    lib=runner.skills
    if "evaluate" in vars(lib):
        raise ValueError("existing strategy override")
    hooks=[]
    def attach(a,ids,seats,arms,n):
        original=delivery(table,a,ids,seats,arms,n)
        side=wp.from_torch(seats.int().contiguous())
        stats=wp.zeros((a.n,8),dtype=int,device=a.dev)
        # Run exactly the frozen mode-2 kernel. Modes 0 and 1 only touch
        # inactive rows. Keeping the archived code allows byte-level checks.
        N=a.n
        padded=wp.zeros(3*N,dtype=int,device=a.dev)
        wp.copy(padded,side,dest_offset=2*N)
        scores=wp.empty((3*N,64),dtype=float,device=a.dev)
        routes=wp.empty((3*N,64,12),dtype=float,device=a.dev)
        aff=wp.empty((3*N,64,6),dtype=float,device=a.dev)
        pp=wp.empty((3*N,64),dtype=int,device=a.dev)
        inputs=[]
        evaluate=lib.evaluate
        def propose(raw,tracks,summary,kin,ticks,alive,golden=False):
            if not golden:
                raise ValueError("gold only")
            out=evaluate(raw,tracks,summary,kin,ticks,alive,golden=golden)
            arrays=[raw,tracks,summary,kin,ticks,alive]
            if not inputs:
                inputs.extend(wp.zeros((3*N,*r.shape[1:]),dtype=r.dtype,device=a.dev) for r in arrays)
            for target,r in zip(inputs,arrays):
                wp.copy(target,r,dest_offset=2*r.size)
            wp.launch(plans,(3*N,64),[N,padded,*inputs,scores,routes,aff,pp],device=a.dev)
            wp.launch(insert,N,[2*N,side,alive,scores,routes,aff,lib.best_score,lib.best_aff,
                      lib.best_route,lib.best_pphase,stats],device=a.dev)
            return out
        hooks.append((original,stats))
        scope.enter_context(patch.object(lib,"evaluate",propose))
        return original
    from contextlib import ExitStack
    with ExitStack() as scope:
        rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    step,stats=hooks.pop()
    a=runner.arena
    pens=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for i,(row,z,m,dr,f,d) in enumerate(zip(rows,stats.numpy(),step.counts.numpy(),
                                a.dr_delay.numpy(),pens,step.diff.numpy(),strict=True)):
        if m[14] or d[3] or sum(f)!=row["alerts"] or m[6]!=m[9]:
            raise ValueError(f"prefix, input or referee mismatch {i} {m} {d}")
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),
                   turns=int(m[1]),delivered=int(m[6]),touch_ticks=int(m[2]),risk_ticks=int(m[3]),
                   press_peak=int(m[5]),steps=int(m[8]),better=int(z[0]),
                   inhibited=int(m[10]),cut_nonzero=int(m[11]),first_inhibit=int(m[12])-1,
                   first_cut=int(m[13])-1,raw_diff=int(d[0])-1,target_diff=int(d[1])-1,
                   drive_diff=int(d[2])-1)
    return rows


def verify(rows):
    path=REFERENCE/"noise_84200000.csv"
    if read(REFERENCE/"finished.json")["files"][path.name]!=digest(path):
        raise ValueError("damaged reference")
    with path.open(encoding="utf8",newline="") as f:
        ref=[r for r in csv.DictReader(f) if r["arm"]=="lag"]
    if len(ref)!=120:
        raise ValueError("bad reference length")
    for idx,(a,b) in enumerate(zip(ref,rows[:120],strict=True)):
        diff={k:(a[k],str(v)) for k,v in b.items() if k in a and str(v)!=a[k]}
        if diff:
            raise ValueError(f"changed old timing {idx} {diff}")
    return len(ref)


def main(dest,restart=False,trim_self=False,shift=0):
    print("available MiB",base.check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<4*1024**3:
        raise RuntimeError("CUDA with 4 GiB free required")
    torch.cuda.set_per_process_memory_fraction(.42)
    print("after CUDA init MiB",base.check_resources(),flush=True)
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    engine,planes=install(),base.nominal()
    old=read(REFERENCE/"protocol.json")
    # The frozen fork intervention is absent. Only its reference outcomes
    # and the pre-fork, unchanged PPO/candidate dependency chain are needed.
    deps={k:v for k,v in old["sha256"].items() if not k.startswith("strategy_v2/mini_fork")}
    for k,h in deps.items():
        if digest(ROOT.parent/k)!=h:
            raise ValueError("changed source "+k)

    for rel in ("strategy_v2/mini_pulse.py","strategy_v2/mini_pulse_gpu.py",
                "strategy_v2/mini_pulse_kernel.py","strategy_v2/mini_heartbeat.py",
                "rival_vision/closed_loop.py","hardware_v3/electronics/delivery.py"):
        deps[rel]=digest(ROOT.parent/rel)
    meta=dict(device=torch.cuda.get_device_name(),engine=engine,planes=planes,sha256=deps,
              reference=digest(REFERENCE/"protocol.json"),dr_seed=base.DR_SEED,seeds=SEEDS,arms=ARMS,
              schedule={str(b):p.stamp(p.schedule(d,rows,shift)) for d,b,rows in batches()},
              files={},verified=120,primary=p.PRIMARY,compare=p.COMPARE,shift_us=shift,gaps=p.GAPS)
    meta=json.loads(json.dumps(meta))
    if any(meta[k]!=old[k] for k in ("engine","planes","dr_seed")) or restart!=dest.exists():
        raise ValueError("changed engine or destination")
    files=[dest/f"{d}_{b}.csv" for d,b,_ in batches()]
    if restart:
        base.resume(dest,meta,files)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    print("after arena init MiB",base.check_resources(),flush=True)
    if trim_self:
        # Drop this worker's cold import pages once. Do not touch any other
        # process or modify the memory guard, job limits or system settings.
        import ctypes
        import gc
        gc.collect()
        k=ctypes.WinDLL("kernel32",use_last_error=True)
        if not k.K32EmptyWorkingSet(ctypes.c_void_p(-1)):
            raise ctypes.WinError(ctypes.get_last_error())
        print("after worker trim MiB",base.check_resources(),flush=True)
    if not restart:
        group=layout(84200000,15)
        table=p.schedule("noise",group,initial=84200000)
        print("matched",verify(run(runner,planes,"noise",group,table)),flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for (d,b,group),file in zip(batches(),files,strict=True):
        if file.name in meta["files"]:
            continue
        start=monotonic()
        rows=run(runner,planes,d,group,p.schedule(d,group,shift))
        with file.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        meta["files"][file.name]=digest(file)
        save(file.with_suffix(".json"),dict(sha256=meta["files"][file.name]))
        print(d,b,sum(r["valid"] for r in rows),round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--shift",type=int,choices=[0,15000],default=0,help="paired heartbeat offset in microseconds")
    cli.add_argument("--resume",dest="restart",action="store_true")
    cli.add_argument("--trim-self",action="store_true")
    main(**vars(cli.parse_args()))
