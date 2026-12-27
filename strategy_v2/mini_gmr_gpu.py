"""Windows CUDA paired GMR experiment. Uses the pinned 294 mm game engine."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from strategy_v2 import mini_gmr as g
from strategy_v2.mini_latency import layout,ROOT,read,digest,play,DR_SEED,nominal
from strategy_v2.mini_dispatch_gpu import check_resources


def delivery(table,align,a,ids,seats,arms,n):
    import warp as wp
    from strategy_v2 import arena_v2 as ar
    from strategy_v2 import mini_gmr_kernels as kern
    if ar.SUBSTEPS!=30 or ar.DT!=.005 or n*len(arms)!=a.n or table.shape!=(a.n,402):
        raise ValueError("unexpected layout or integration interval")
    side=wp.from_torch(seats.int().contiguous())
    profile=wp.array(table,dtype=int,device=a.dev)
    memory=wp.zeros((a.n,8),dtype=float,device=a.dev)
    counts=wp.zeros((a.n,9),dtype=int,device=a.dev)
    prior=wp.zeros((a.n,2),dtype=float,device=a.dev)
    d=a.data
    args=[int(align),side,a.active,profile,a.dr_delay,a.dr_params,a.cmd,a._cmd_exec,
          memory,counts,a.foul_counts,prior]
    observe=[side,a.active,a.flags,d.qpos,d.qvel,a._cmd_exec,counts]

    def step():
        t=a._controls
        if a._ended or t>=a.max_control_steps:
            raise RuntimeError("period ended")
        if t%32==0:
            wp.synchronize_device(a.dev)
            check_resources()
        wp.launch(ar._limit_and_delay_cmd,(a.n,2),
                  [a.cmd,a._cmd_prev,a._cmd_exec,a.active,a.dr_params,a.dr_delay,a.health],device=a.dev)
        for k in range(30):
            wp.launch(kern.apply,a.n,[t,k,*args],device=a.dev)
            wp.capture_launch(a._graph)
            wp.launch(kern.observe,a.n,observe,device=a.dev)
        wp.launch(ar._referee_v2,a.n,
                  [d.qpos,d.qvel,a._cmd_exec,a.flags,a.active,a.stall,a.stats,a.ticks,
                   a.max_control_steps*ar.SUBSTEPS,a.q0,a.health,a._pin_streak,a.foul_counts,
                   a.step_foul_penalty,a.live_score,a._event_q,a._colors,a._values],device=a.dev)
        a._controls+=1
    step.counts=counts
    return step


def run(runner,planes,domain,group,*,legacy=False,align=True):
    arms,timing=(g.previous.ARMS,g.previous.TIMING) if legacy else (g.ARMS,g.TIMING)
    table=g.legacy(group) if legacy else g.schedule(group)
    hooks=[]
    def attach(*args):
        hooks.append(delivery(table,align,*args))
        return hooks[-1]
    rows=play(runner,planes,domain,group,arms,timing=timing,delivery=attach)[0]
    a=runner.arena
    side=np.array([r["side"] for r in rows])
    f=a.foul_counts.numpy()[np.arange(a.n),side]
    for row,metric,dr,penalty in zip(rows,hooks[0].counts.numpy(),a.dr_delay.numpy(),f,strict=True):
        if sum(penalty)!=row["alerts"]:
            raise ValueError("referee mismatch")
        row.update(dr=int(dr),ram=int(penalty[0]),pin=int(penalty[1]),reset=int(penalty[2]),
                   reversals=int(metric[1]),touch_ticks=int(metric[2]),risk_ticks=int(metric[3]),
                   press_peak=int(metric[5]),changes=int(metric[6]),steps=int(metric[8]))
    return rows


def verify(rows):
    path=g.REFERENCE/"noise_75200000.csv"
    if digest(path)!=read(g.REFERENCE/"finished.json")["files"][path.name]:
        raise ValueError("unexpected reference")
    with path.open(encoding="utf8",newline="") as f:
        old=list(csv.DictReader(f))
    if len(old)!=960:
        raise ValueError("bad reference size")
    for i,(a,b) in enumerate(zip(old,rows,strict=True)):
        if any(str(b[k])!=v for k,v in a.items()):
            raise ValueError(f"replay mismatch row {i}: {a} {b}")
    return len(old)


def config():
    dep=read(g.REFERENCE/"protocol.json")["sha256"]
    for k,v in dep.items():
        if digest(ROOT.parent/k)!=v:
            raise ValueError("changed reference source "+k)
    for k in ("strategy_v2/mini_gmr.py","strategy_v2/mini_gmr_kernels.py","strategy_v2/mini_gmr_gpu.py",
              "hardware_v3/electronics/gmr.py","hardware_v3/electronics/chassis_link.py"):
        dep[k]=digest(ROOT.parent/k)
    return dict(sha256=dep,reference=digest(g.REFERENCE/"protocol.json"),
                boards=g.SEEDS,count=g.COUNT,blocks=g.BLOCKS,arms=g.ARMS,comparisons=g.PAIRS,
                schedule={str(s):g.stamp(g.schedule(group)) for _,s,group in g.batches()},
                dr_seed=DR_SEED,uart_us=g.UART_US,verified=960,files={})


def resume(dest,meta,paths):
    if (dest/"finished.json").exists() or read(dest/"protocol.json")!=meta:
        raise ValueError("already complete or protocol changed")
    for path in paths:
        stamp=path.with_suffix(".json")
        if not (path.exists() or stamp.exists()):
            continue
        if not stamp.exists() or read(stamp)!={"sha256":digest(path)}:
            raise ValueError("partial or damaged batch "+path.name)
        meta["files"][path.name]=digest(path)


def main(dest,restart=False):
    print("available MiB",check_resources(startup=True),flush=True)
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    from hardware_v3.electronics.gmr import verify as vendor
    engine=install()
    planes=nominal()
    meta=config()
    meta.update(device=torch.cuda.get_device_name(),engine=engine,planes=planes,source=vendor())
    meta=json.loads(json.dumps(meta))
    ref=read(g.previous.REFERENCE/"protocol.json")
    if (ref["planes"]!=meta["planes"] or ref["engine"]!=meta["engine"] or DR_SEED!=ref["dr_seed"]
            or restart!=dest.exists()):
        raise ValueError("unexpected hardware, engine or destination")
    cases=[("noise",s,layout(s,g.COUNT),True) for s in (75200000,75200015)]
    cases.extend((*case,False) for case in g.batches())
    paths=[dest/f"{d}_{s}.csv" for d,s,_,_ in cases]
    if restart:
        resume(dest,meta,paths)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    if not restart:
        count=verify(run(runner,planes,"noise",cases[0][2],legacy=True,align=False))
        print("reference",count,flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for (d,s,group,old),p in zip(cases,paths,strict=True):
        if p.name in meta["files"]:
            continue
        start=monotonic()
        rows=run(runner,planes,d,group,legacy=old)
        with p.open("x",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        meta["files"][p.name]=digest(p)
        save(p.with_suffix(".json"),dict(sha256=meta["files"][p.name]))
        print(p.name,len(rows),sum(r["valid"] for r in rows),round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--resume",dest="restart",action="store_true")
    main(**vars(p.parse_args()))
