"""GPU gold route study. Uses only the live observations for planning."""
from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from strategy_v2 import mini_cross as x
from strategy_v2 import mini_plan_gen as gen
from strategy_v2.mini_signal import base,g,ROOT,layout,digest,read

SEEDS={"fixed":80100000,"noise":80200000}
ARMS=("lag","late","push","entry","open","window","rolling","edge")
TIMING={a:(3,0,0) for a in ARMS}
REFERENCE=ROOT/"results/mini_cross"
FIELDS=("slot","free","lost","count","old","alt","score","age","seen","x","y","ox","oy",
        "ax","ay","bx","by","sx","sy","ex","ey","reason","eta","risk","current","phase",
        "chosen","switch","empty","remaining","replacement")


def batches():
    for domain,first in SEEDS.items():
        for b in range(4):
            seed=first+b*15
            yield domain,seed,layout(seed,15)


def schedule(group):
    rows=[]
    for b,_,_ in group:
        domain=next(k for k,x in SEEDS.items() if x<=b<x+60)
        beat,driver=g.phase(g.SEEDS[domain]+b-SEEDS[domain])
        step=(g.timeline(g.costs(b),beat,driver,True)+4999)//5000
        rows.append([1,((driver+4999)//5000)%2,*step])
    return np.tile(np.array(rows,dtype=np.int32),(len(ARMS),1))


def run(runner,planes,domain,group,table):
    import torch
    import warp as wp
    from strategy_v2.mini_plan_warp import plans
    from strategy_v2.mini_plan_kernel import merge,reconsider
    lib=runner.skills
    hooks=[]
    if "execute" in vars(lib) or "evaluate" in vars(lib):
        raise ValueError("conflicting controller intervention")
    def attach(a,ids,seats,arms,n):
        original=base.delivery(table,True,a,ids,seats,arms,n)
        side=wp.from_torch(seats.int().contiguous())
        stats=wp.zeros((a.n,8),dtype=int,device=a.dev)
        trace=wp.zeros((n,400,len(FIELDS)),dtype=float,device=a.dev)
        switchbuf=wp.empty_like(runner._switch_buf)
        scores=wp.empty((a.n,64),dtype=float,device=a.dev)
        routes=wp.empty((a.n,64,12),dtype=float,device=a.dev)
        aff=wp.empty((a.n,64,6),dtype=float,device=a.dev)
        pp=wp.empty((a.n,64),dtype=int,device=a.dev)
        evaluate,execute=lib.evaluate,lib.execute
        first=torch.full((a.n,),-1,dtype=torch.int32,device=ids.device)
        bad=torch.zeros_like(first,dtype=torch.bool)
        q,v,cars,cmd,active=[wp.to_torch(b) for b in (a.data.qpos,a.data.qvel,a.cars_v2,a.cmd,a.active)]
        ref=ids%n
        def propose(raw,tracks,summary,kin,ticks,alive,golden=False):
            if not golden:
                raise ValueError("gold only")
            out=evaluate(raw,tracks,summary,kin,ticks,alive,golden=golden)
            wp.launch(plans,(a.n,64),[n,side,raw,tracks,summary,kin,ticks,alive,
                                      scores,routes,aff,pp],device=a.dev)
            wp.launch(merge,a.n,[a._controls,n,side,alive,raw,kin,lib.cand_score,scores,routes,aff,
                      lib.best_score,lib.best_aff,lib.best_route,lib.best_pphase,stats,trace],device=a.dev)
            return out
        def policy(raw,kin,ticks,alive,mask,chosen,switch,command):
            wp.copy(switchbuf,switch)
            wp.launch(reconsider,a.n,[a._controls,n,side,alive,raw,ticks,lib.best_route,lib.best_aff,
                      lib.exec_skill,lib.exec_phase,lib.exec_route,lib.exec_meta,lib.exec_stall,
                      chosen,switchbuf,stats,trace],device=a.dev)
            return execute(raw,kin,ticks,alive,mask,chosen,switchbuf,command)
        def recorded():
            t=a._controls
            live=(first<0)&((active!=0)|(active[ref]!=0))
            for value in (q,v,cars,active):
                bad.logical_or_(live&(value!=value[ref]).reshape(a.n,-1).any(dim=1))
            other=cmd.view(a.n,2,2)[ids,1-seats]
            bad.logical_or_(live&(other!=other[ref]).any(dim=1))
            first.masked_fill_(live&(cmd!=cmd[ref]).any(dim=1),t)
            original()
        hooks.append((original,stats,trace,first,bad))
        scope.enter_context(patch.object(lib,"evaluate",propose))
        scope.enter_context(patch.object(lib,"execute",policy))
        return recorded
    with ExitStack() as scope:
        rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    step,stats,trace,first,bad=hooks.pop()
    if bad.any().item():
        raise ValueError("unmatched trajectory before first different command")
    a=runner.arena
    pens=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for i,(row,z,m,dr,f,j) in enumerate(zip(rows,stats.numpy(),step.counts.numpy(),
                                a.dr_delay.numpy(),pens,first.cpu().numpy(),strict=True)):
        if z[0] or sum(f)!=row["alerts"]:
            raise ValueError(f"candidate or referee mismatch {i} {z}")
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),reversals=int(m[1]),
                   touch_ticks=int(m[2]),risk_ticks=int(m[3]),press_peak=int(m[5]),changes=int(m[6]),
                   steps=int(m[8]),feasible=int(z[1]),better=int(z[2]),inserted=int(z[3])-1,
                   blitz=int(z[4]),empty=int(z[5]),shorter=int(z[6]),renewed=int(z[7])-1,wire=int(j))
    audit=[]
    data=trace.numpy()
    for i,t in np.argwhere((data[:,:,3]>0)|(data[:,:,5]>data[:,:,4]+.0001)|(data[:,:,28]>0)|(data[:,:,29]>0)):
        row=rows[i]
        if t*30>=row["steps"]:
            raise ValueError("post-match record")
        audit.append(dict(seed=row["seed"],role=row["role"],side=row["side"],tick=int(t),
            **dict(zip(FIELDS,map(float,data[i,t]),strict=True))))
    return rows,audit


def verify(rows):
    p=REFERENCE/"noise_79200000.csv"
    if read(REFERENCE/"finished.json")["files"][p.name]!=digest(p):
        raise ValueError("damaged reference")
    with p.open(encoding="utf8",newline="") as f:
        ref=[r for r in csv.DictReader(f) if r["arm"]=="lag"]
    if len(ref)!=120:
        raise ValueError("reference length")
    for a,b in zip(ref,rows[:120],strict=True):
        if any(a[k]!=str(b[k]) for k in a if k in b):
            raise ValueError("baseline changed")
    return len(ref)


def main(dest,restart=False,trim_self=False):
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
    deps=dict(old["sha256"])
    for k,h in deps.items():
        if digest(ROOT.parent/k)!=h:
            raise ValueError("changed source "+k)
    if gen.TARGET.read_text(encoding="utf8")!=gen.generated():
        raise ValueError("candidate source changed")
    for p in ("mini_plan.py","mini_plan_gen.py","mini_plan_warp.py","mini_plan_kernel.py"):
        deps["strategy_v2/"+p]=digest(ROOT/p)
    meta=dict(device=torch.cuda.get_device_name(),engine=engine,planes=planes,sha256=deps,
              reference=digest(REFERENCE/"protocol.json"),dr_seed=base.DR_SEED,seeds=SEEDS,arms=ARMS,
              schedule={str(b):g.stamp(schedule(rows)) for _,b,rows in batches()},files={},verified=120)
    meta=json.loads(json.dumps(meta))
    if any(meta[k]!=old[k] for k in ("engine","planes","dr_seed")) or restart!=dest.exists():
        raise ValueError("changed engine or destination")
    files=[dest/f"{d}_{b}{suffix}.csv" for d,b,_ in batches() for suffix in ("","_events")]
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
        group=layout(79200000,15)
        table=x.schedule(group)
        table[:,0]=1
        print("matched",verify(run(runner,planes,"noise",group,table)[0]),flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for i,(d,b,group) in enumerate(batches()):
        paths=files[2*i:2*i+2]
        if all(p.name in meta["files"] for p in paths):
            continue
        start=monotonic()
        rows,events=run(runner,planes,d,group,schedule(group))
        for p,part in zip(paths,(rows,events),strict=True):
            if p.name in meta["files"]:
                with p.open(encoding="utf8",newline="") as f:
                    if list(csv.DictReader(f))!=[{k:str(v) for k,v in r.items()} for r in part]:
                        raise ValueError("changed partial rerun")
                continue
            with p.open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=part[0])
                w.writeheader()
                w.writerows(part)
            meta["files"][p.name]=digest(p)
            save(p.with_suffix(".json"),dict(sha256=meta["files"][p.name]))
        print(d,b,sum(r["valid"] for r in rows),len(events),round(monotonic()-start,2),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--resume",dest="restart",action="store_true")
    p.add_argument("--trim-self",action="store_true",help="Windows, trim this worker once after initialization")
    main(**vars(p.parse_args()))
