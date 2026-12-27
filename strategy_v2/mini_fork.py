"""Matched gold games with counterfactual commands from the frozen route executor."""
from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from copy import copy
from strategy_v2 import mini_commit as c
from strategy_v2.mini_commit import final_delivery
from strategy_v2 import mini_plan_gen as gen
from strategy_v2.mini_signal import base,g,ROOT,layout,digest,read

SEEDS={"fixed":84100000,"noise":84200000}
ARMS=("lag","late","now","empty","recent","glide","rescue","occupied")
TIMING={a:(3,0,0) for a in ARMS}
REFERENCE=ROOT/"results/mini_commit"
FIELDS=c.FIELDS+("old_age","new_age","old_k","new_k","prev_x","prev_y","old_x","old_y",
                 "new_x","new_y","fork")
MUTABLE=("exec_skill","exec_phase","exec_pphase","exec_route","exec_meta","exec_stall",
         "switch_counts","skill_usage")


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
    from strategy_v2.mini_commit_kernel import insert,gate,confirm
    from strategy_v2.mini_fork_kernel import shadow_switch,select
    from strategy_v2.skills import SkillLibraryGPU
    from strategy_v2.mini_motion import translated
    lib=runner.skills
    hooks=[]
    if "execute" in vars(lib) or "evaluate" in vars(lib):
        raise ValueError("conflicting controller intervention")
    def attach(a,ids,seats,arms,n):
        original=base.delivery(table,True,a,ids,seats,arms,n)
        side=wp.from_torch(seats.int().contiguous())
        stats=wp.zeros((a.n,8),dtype=int,device=a.dev)
        trace=wp.zeros((a.n,400,len(FIELDS)),dtype=float,device=a.dev)
        switchbuf=wp.empty_like(runner._switch_buf)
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
        sensed=[]
        memory=wp.zeros((N,3),dtype=float,device=a.dev)
        count=wp.to_torch(original.counts)
        prior=torch.zeros((N,2),device=ids.device,dtype=torch.int32)
        evaluate,execute=lib.evaluate,lib.execute
        first=torch.full((a.n,),-1,dtype=torch.int32,device=ids.device)
        bad=torch.zeros_like(first,dtype=torch.bool)
        q,v,cars,cmd,active=[wp.to_torch(b) for b in (a.data.qpos,a.data.qvel,a.cars_v2,a.cmd,a.active)]
        ref=ids%n
        scratch=copy(lib)
        for key in MUTABLE:
            setattr(scratch,key,wp.empty_like(getattr(lib,key)))
        buffer=wp.empty_like(a.cmd)
        prev=torch.zeros((N,2),device=ids.device)
        def preview(raw,kin,ticks,alive,mask,chosen,do_switch,command):
            for key in MUTABLE:
                wp.copy(getattr(scratch,key),getattr(lib,key))
            wp.copy(buffer,command)
            SkillLibraryGPU.execute(scratch,raw,kin,ticks,alive,mask,chosen,do_switch,buffer)
            pred,invalid=translated(wp.to_torch(buffer).view(N,2,2)[ids,seats],.65)
            return pred,invalid
        def propose(raw,tracks,summary,kin,ticks,alive,golden=False):
            if not golden:
                raise ValueError("gold only")
            out=evaluate(raw,tracks,summary,kin,ticks,alive,golden=golden)
            sensed[:]=[tracks]
            arrays=[raw,tracks,summary,kin,ticks,alive]
            if not inputs:
                inputs.extend(wp.zeros((3*N,*r.shape[1:]),dtype=r.dtype,device=a.dev) for r in arrays)
            for target,r in zip(inputs,arrays):
                wp.copy(target,r,dest_offset=2*r.size)
            wp.launch(plans,(3*N,64),[N,padded,*inputs,scores,routes,aff,pp],device=a.dev)
            wp.launch(insert,N,[2*N,side,alive,scores,routes,aff,lib.best_score,lib.best_aff,
                      lib.best_route,lib.best_pphase,stats],device=a.dev)
            return out
        def policy(raw,kin,ticks,alive,mask,chosen,switch,command):
            wp.copy(switchbuf,switch)
            t=a._controls
            # Run the archived gate in baseline mode for ALL worlds. No switches
            # are changed here. The 4 bit locates eligible pre-push proposals.
            wp.launch(gate,N,[t,N,side,alive,raw,ticks,lib.best_route,lib.best_aff,
                      lib.exec_skill,lib.exec_phase,lib.exec_pphase,lib.exec_route,lib.exec_meta,
                      lib.exec_stall,chosen,switchbuf,stats,memory,trace],device=a.dev)
            if t%2==0:
                wp.launch(shadow_switch,N,[t,side,trace,switchbuf],device=a.dev)
                new,invalid=preview(raw,kin,ticks,alive,mask,chosen,switchbuf,command)
                # Both executions start at the same snapshot and use the same
                # sidestep logic. Hold a separate copy of the new route/phase.
                alt_phase=wp.clone(scratch.exec_phase)
                alt_route=wp.clone(scratch.exec_route)
                wp.copy(switchbuf,switch)
                old,rejected=preview(raw,kin,ticks,alive,mask,chosen,switchbuf,command)
                wire=wp.from_torch(torch.round(torch.stack((prev,old,new),1)*1000.))
                wp.launch(select,N,[t,n,side,sensed[0],scratch.exec_route,alt_route,
                    scratch.exec_phase,alt_phase,wire,switchbuf,stats,trace],device=a.dev)
            out=execute(raw,kin,ticks,alive,mask,chosen,switchbuf,command)
            if t%2==0:
                moved=(wp.to_torch(switchbuf)[ids,seats]!=wp.to_torch(switch)[ids,seats])
                expected=torch.where(moved[:,None],new,old)
                actual,err=translated(cmd.view(N,2,2)[ids,seats],.65)
                bad.logical_or_((active!=0)&(invalid|rejected|err|(expected!=actual).any(1)))
            wp.launch(confirm,N,[a._controls,n,side,alive,lib.exec_skill,lib.exec_meta,ticks,
                                stats,trace],device=a.dev)
            return out
        def recorded():
            t=a._controls
            live=(first<0)&((active!=0)|(active[ref]!=0))
            for value in (q,v,cars,active):
                bad.logical_or_(live&(value!=value[ref]).reshape(a.n,-1).any(dim=1))
            other=cmd.view(a.n,2,2)[ids,1-seats]
            bad.logical_or_(live&(other!=other[ref]).any(dim=1))
            first.masked_fill_(live&(cmd!=cmd[ref]).any(dim=1),t)
            # Store pre-step totals on the last active control tick, even
            # when the substep observer stops before the command arrives.
            for j,k in enumerate((1,6)):
                prior[:,j]=torch.where(active!=0,count[:,k],prior[:,j])
            prev.copy_(cmd.view(N,2,2)[ids,seats])
            original()
        hooks.append((original,stats,trace,first,bad,prior))
        scope.enter_context(patch.object(lib,"evaluate",propose))
        scope.enter_context(patch.object(lib,"execute",policy))
        return recorded
    with ExitStack() as scope:
        rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    step,stats,trace,first,bad,prior=hooks.pop()
    prior=prior.cpu().numpy()
    if bad.any().item():
        raise ValueError("shadow execution mismatch or divergent prefix")
    a=runner.arena
    pens=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for i,(row,z,m,dr,f,j) in enumerate(zip(rows,stats.numpy(),step.counts.numpy(),
                                a.dr_delay.numpy(),pens,first.cpu().numpy(),strict=True)):
        if z[7] or sum(f)!=row["alerts"]:
            raise ValueError(f"candidate or referee mismatch {i} {z}")
        arrival,valid=final_delivery(int(m[8]),int(dr),table[i])
        if m[6]-prior[i,1]!=int(arrival<30) or not 0<=m[1]-prior[i,0]<=m[6]-prior[i,1]:
            raise ValueError("bad last sample")
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),reversals=int(m[1]),
                   touch_ticks=int(m[2]),risk_ticks=int(m[3]),press_peak=int(m[5]),changes=int(m[6]),
                   steps=int(m[8]),arrival=arrival,prior_turns=int(prior[i,0]),
                   delivered=int(m[6] if valid else prior[i,1]),turns=int(m[1] if valid else prior[i,0]),
                   better=int(z[0]),held=int(z[1]),calls=int(z[2]),native=int(z[3]),denied=int(z[4]),
                   forced=int(z[5]),first=int(z[6])-1,wire=int(j))
    audit=[]
    data=trace[:len(group)].numpy()
    for i,t in np.argwhere(data[:,:,0]>0):
        row=rows[i]
        if t*30>=row["steps"]:
            raise ValueError("post-match record")
        audit.append(dict(seed=row["seed"],role=row["role"],side=row["side"],tick=int(t),
            **dict(zip(FIELDS,map(float,data[i,t]),strict=True))))
    return rows,audit


def verify(rows):
    p=REFERENCE/"noise_82200000.csv"
    if read(REFERENCE/"finished.json")["files"][p.name]!=digest(p):
        raise ValueError("damaged reference")
    with p.open(encoding="utf8",newline="") as f:
        ref=[r for r in csv.DictReader(f) if r["arm"] in ("lag","now")]
    twin=[r for r in rows if r["arm"] in ("lag","now")]
    if len(ref)!=240 or ref!=[{k:str(v) for k,v in row.items()} for row in twin]:
        raise ValueError("frozen lag/now reference changed")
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
    for p in ("mini_fork.py","mini_fork_kernel.py"):
        deps["strategy_v2/"+p]=digest(ROOT/p)
    meta=dict(device=torch.cuda.get_device_name(),engine=engine,planes=planes,sha256=deps,
              reference=digest(REFERENCE/"protocol.json"),dr_seed=base.DR_SEED,seeds=SEEDS,arms=ARMS,
              schedule={str(b):g.stamp(schedule(rows)) for _,b,rows in batches()},files={},verified=240,primary=["empty","lag"])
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
        group=layout(82200000,15)
        table=c.schedule(group)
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
