"""Apply dispatch times inside the 30 physics substeps. Frozen opponents and referee."""
from argparse import ArgumentParser
import ctypes
import csv
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from strategy_v2.mini_delivery import schedule
from strategy_v2.mini_latency import layout,ROOT,read,digest,play,DR_SEED,CUT,nominal

# All arms mode 3. lag receives a full substep-queue delay, repeat uses the
# original before-limiter delay. They must match for every state and decision.
ARMS=("pair","lag","late","repeat","periodic5","ready5","periodic20","ready20")
STARTS={"fixed":75100000,"noise":75200000}
COUNT=15
BLOCKS=2
REFERENCE=ROOT/"results/mini_latency"
TIMING={a:(3,0,400 if a=="repeat" else CUT if a=="late" else 0) for a in ARMS}


def check_resources(*,startup=False):
    """Local Windows laptop only. Leave other jobs alone and stop this worker on pressure."""
    if os.name!="nt":
        raise RuntimeError("this experiment uses the local Windows resource monitor")
    class Memory(ctypes.Structure):
        _fields_=[("size",ctypes.c_uint32),("load",ctypes.c_uint32),
                  ("total",ctypes.c_uint64),("free",ctypes.c_uint64),("other",ctypes.c_uint64*5)]
    status=Memory(size=ctypes.sizeof(Memory))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    available=status.free//(1024*1024)
    query=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
        "--format=csv,noheader,nounits","--id=0"],timeout=4,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    gpu=int(query.strip())
    if available<(2250 if startup else 900) or gpu<(4000 if startup else 1550):
        raise RuntimeError(f"stop this experiment: available RAM {available} MiB, VRAM {gpu} MiB")
    return available,gpu


def batches():
    for domain,first in STARTS.items():
        for j in range(BLOCKS):
            seed=first+j*COUNT
            yield domain,seed,layout(seed,COUNT)


def offsets():
    return {a:(schedule(int(a[5:]),on_ready=True) if a.startswith("ready") else
               schedule(int(a[8:])) if a.startswith("periodic") else
               np.full(400,30 if a=="lag" else 0,np.int32)) for a in ARMS}


def delivery(a,ids,seats,arms,n):
    import torch
    import warp as wp
    from strategy_v2 import arena_v2 as ar
    if tuple(arms)!=ARMS or ar.SUBSTEPS!=30 or ar.DT!=.005 or n*len(arms)!=a.n:
        raise ValueError("unexpected layout or integration interval")
    wait=offsets()
    for v in wait.values():
        if not np.array_equal(np.tile(v[:4],100),v):
            raise ValueError("expected four-phase cycle")
    phases=[]
    for t in range(4):
        lag=np.repeat([wait[k][t] for k in arms],n)
        # One update at each distinct arrival. Others retain their previous command.
        indices=sorted({0,30,*lag.tolist()})
        phases.append([(torch.as_tensor((lag>i)[:,None],device=ids.device),j-i)
                       for i,j in zip(indices,indices[1:])])
    last=torch.zeros((a.n,2),device=ids.device)
    active=wp.to_torch(a.active)
    executed=wp.to_torch(a._cmd_exec).reshape(a.n,2,2)

    def step():
        if a._ended or a._controls>=a.max_control_steps:
            raise RuntimeError("period ended")
        if a._controls%32==0:
            wp.synchronize_device(a.dev)
            check_resources()
        wp.launch(ar._limit_and_delay_cmd,(a.n,2),
                  [a.cmd,a._cmd_prev,a._cmd_exec,a.active,a.dr_params,a.dr_delay,a.health],device=a.dev)
        current=executed[ids,seats]
        last.masked_fill_(active[:,None]==0,0.)
        for holding,k in phases[a._controls%4]:
            executed[ids,seats]=torch.where(holding,last,current)
            for _ in range(k):
                wp.capture_launch(a._graph)
        last.copy_(current)
        d=a.data
        wp.launch(ar._referee_v2,a.n,
                  [d.qpos,d.qvel,a._cmd_exec,a.flags,a.active,a.stall,a.stats,a.ticks,
                   a.max_control_steps*ar.SUBSTEPS,a.q0,a.health,a._pin_streak,a.foul_counts,
                   a.step_foul_penalty,a.live_score,a._event_q,a._colors,a._values],device=a.dev)
        a._controls+=1
    return step


def verify(rows):
    ref=REFERENCE/"fixed_74100000.csv"
    if digest(ref)!=read(REFERENCE/"finished.json")["files"][ref.name]:
        raise ValueError("reference hash")
    with ref.open(encoding="utf8",newline="") as f:
        old=[r for r in csv.DictReader(f) if r["arm"] in ("pair","lag","late","repeat")]
    new=[{k:str(v) for k,v in r.items()} for r in rows if r["arm"] in ("pair","lag","late","repeat")]
    if old!=new or len(old)!=480:
        raise ValueError("failed to reproduce previous timing trial")
    return len(old)


def resume(dest,meta):
    if (dest/"finished.json").exists():
        raise FileExistsError("already complete")
    saved=read(dest/"protocol.json")
    if saved!=json.loads(json.dumps(dict(meta,verified=480))):
        raise ValueError("cannot resume across protocol changes")
    for domain,seed,_ in batches():
        path=dest/f"{domain}_{seed}.csv"
        stamp=path.with_suffix(".json")
        if not (path.exists() or stamp.exists()):
            continue
        if not stamp.exists() or read(stamp)!={"sha256":digest(path)}:
            raise ValueError("incomplete or changed batch "+path.name)
        meta["files"][path.name]=digest(path)
    meta["verified"]=480


def main(dest,*,restart=False):
    print("available MiB",check_resources(startup=True),flush=True)
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    engine=install()
    base=read(REFERENCE/"protocol.json")
    planes=nominal()
    deps={k:digest(ROOT.parent/k) for k in base["sha256"]}
    for k,v in deps.items():
        if k!="strategy_v2/mini_race_gpu.py" and base["sha256"][k]!=v:
            raise ValueError("changed dependency "+k)
    for k in ("strategy_v2/mini_dispatch_gpu.py","strategy_v2/mini_delivery.py","hardware_v3/electronics/delivery.py"):
        deps[k]=digest(ROOT.parent/k)
    if (json.loads(json.dumps(engine))!=base["engine"] or json.loads(json.dumps(planes))!=base["planes"]
            or DR_SEED!=base["dr_seed"] or (dest.exists()!=restart)):
        raise ValueError("changed engine, sensors or existing output")
    meta=dict(timing=TIMING,cycle={a:v[:4].tolist() for a,v in offsets().items()},
              seeds=STARTS,blocks=BLOCKS,count=COUNT,sha256=deps,
              device=torch.cuda.get_device_name(),base=digest(REFERENCE/"protocol.json"),files={})
    if restart:
        resume(dest,meta)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    def run(domain,group):
        return play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=delivery)[0]
    if not restart:
        meta["verified"]=verify(run("fixed",layout(74100000,COUNT)))
        print("matched",meta["verified"],flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for domain,seed,group in batches():
        path=dest/f"{domain}_{seed}.csv"
        if path.name in meta["files"]:
            continue
        start=monotonic()
        rows=run(domain,group)
        with path.open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        meta["files"][path.name]=digest(path)
        save(path.with_suffix(".json"),{"sha256":meta["files"][path.name]})
        print(path.name,len(rows),sum(r["valid"] for r in rows),round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--resume",dest="restart",action="store_true")
    main(**vars(p.parse_args()))
