"""GPU paired audit of camera holds and stale obstacle responses. No hardware I/O."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from time import monotonic
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from strategy_v2 import mini_yield as y
from strategy_v2.mini_signal import base,g,ROOT,layout,digest,read

SEEDS={"fixed":79100000,"noise":79200000}
ARMS=("lag","late","clock","expire","latest","predict","relative","guard")
TIMING={a:(3,0,0) for a in ARMS}
REFERENCE=ROOT/"results/mini_yield"
FIELDS=("age_plus_one","visible","kin_age","bits","tau","mx","my","fx","fy","ax","ay","vx","vy","dx","dy")
TRUTH=("x","y","op_x","op_y","op_anchor_x","op_anchor_y","op_150_x","op_150_y","op_300_x","op_300_y")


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
    from strategy_v2.mini_yield_kernel import on_obstacle
    from strategy_v2.mini_cross_kernel import act,once
    skills,model=runner.skills,runner.opp_model
    hooks=[]
    if "execute" in vars(skills) or "update" in vars(model):
        raise ValueError("conflicting intervention")
    def attach(a,ids,seats,arms,n):
        original=base.delivery(table,True,a,ids,seats,arms,n)
        side=wp.from_torch(seats.int().contiguous())
        stock=wp.zeros((a.n,5),dtype=int,device=a.dev)
        count=wp.zeros((a.n,6),dtype=int,device=a.dev)
        last=wp.zeros((a.n,5),dtype=float,device=a.dev)
        events=wp.zeros((n,400,len(FIELDS)),dtype=float,device=a.dev)
        shadow=wp.empty_like(a.cars_v2)
        update,execute=model.update,skills.execute
        first=torch.full((a.n,),-1,dtype=torch.int32,device=ids.device)
        bad=torch.zeros_like(first,dtype=torch.bool)
        history=torch.empty((400,n,4),dtype=torch.float32,device=ids.device)
        q,v,cars,cmd,active=[wp.to_torch(b) for b in (a.data.qpos,a.data.qvel,a.cars_v2,a.cmd,a.active)]
        ref=ids%n
        def filter_step(raw,summary,active):
            wp.launch(once,(a.n,2),[n,side,a.ticks,raw,shadow],device=a.dev)
            return update(shadow,summary,active)
        def policy(raw,kin,ticks,active,mask,chosen,switch,cmd):
            out=execute(raw,kin,ticks,active,mask,chosen,switch,cmd)
            # n=all worlds forces stock sidestep validation only.
            wp.launch(on_obstacle,a.n,[a._controls,a.n,side,raw,kin,ticks,active,mask,skills.exec_skill,
                      skills.exec_phase,skills.exec_route,skills.exec_meta,cmd,stock],device=a.dev)
            wp.launch(act,a.n,[a._controls,n,side,ticks,active,raw,kin,skills.exec_phase,
                      skills.exec_route,stock,cmd,last,count,events],device=a.dev)
            return out
        def recorded():
            # Read-only observer after wheel allocation. No state from this
            # closure is ever available to policy() or filter_step().
            t=a._controls
            history[t].copy_(q[:n,:4])
            live=(first<0)&((active!=0)|(active[ref]!=0))
            for x in (q,v,cars,active):
                bad.logical_or_(live&(x!=x[ref]).reshape(a.n,-1).any(dim=1))
            other=cmd.view(a.n,2,2)[ids,1-seats]
            bad.logical_or_(live&(other!=other[ref]).any(dim=1))
            first.masked_fill_(live&(cmd!=cmd[ref]).any(dim=1),t)
            original()
        hooks.append((original,stock,count,events,history,first,bad))
        scope.enter_context(patch.object(model,"update",filter_step))
        scope.enter_context(patch.object(skills,"execute",policy))
        return recorded
    with ExitStack() as scope:
        rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    step,stock,count,events,history,first,bad=hooks.pop()
    if bad.any().item():
        raise ValueError("mismatched physical or sensor prefix")
    a=runner.arena
    pens=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for row,z,c,m,dr,f,j in zip(rows,stock.numpy(),count.numpy(),step.counts.numpy(),
                                a.dr_delay.numpy(),pens,first.cpu().numpy(),strict=True):
        if z[4] or c[3] or c[0]!=z[0] or sum(f)!=row["alerts"]:
            raise ValueError("inconsistent avoidance or referee counts")
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),reversals=int(m[1]),
                   touch_ticks=int(m[2]),risk_ticks=int(m[3]),press_peak=int(m[5]),changes=int(m[6]),
                   steps=int(m[8]),events=int(z[0]),trigger=int(z[1]) if z[0] else -1,
                   skill_trigger=int(z[2]) if z[0] else -1,visible_trigger=int(z[3]) if z[0] else -1,
                   held=int(c[2]),actions=int(c[4]),changed=int(c[5])-1,wire=int(j))
    audit=[]
    h=history.cpu().numpy()*1000
    data=events.numpy()
    for i,t in np.argwhere(data[:,:,0]>0):
        row=rows[i]
        j=row["side"]*2
        origin=t-int(data[i,t,0])+1
        if not 0<=origin<=t:
            raise ValueError("invalid last observation")
        truth=[*h[t,i,j:j+2],*h[t,i,2-j:4-j],*h[origin,i,2-j:4-j]]
        for k in (1,2):
            truth.extend(h[t+k,i,2-j:4-j] if (t+k)*30<row["steps"] else [-1.,-1.])
        audit.append(dict(seed=row["seed"],role=row["role"],side=row["side"],tick=int(t),
            **dict(zip(FIELDS,map(float,data[i,t]),strict=True)),**dict(zip(TRUTH,map(float,truth),strict=True))))
    return rows,audit


def verify(rows):
    p=REFERENCE/"noise_78200000.csv"
    if read(REFERENCE/"finished.json")["files"][p.name]!=digest(p):
        raise ValueError("damaged reference")
    with p.open(encoding="utf8",newline="") as f:
        ref=[r for r in csv.DictReader(f) if r["arm"]=="lag"]
    if len(ref)!=120:
        raise ValueError("reference length")
    for a,b in zip(ref,rows[:120],strict=True):
        if any(a[k]!=str(b[k]) for k in a):
            raise ValueError("baseline changed")
    return len(ref)


def main(dest,restart=False):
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
    for p in ("mini_cross.py","mini_cross_kernel.py"):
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
    if not restart:
        group=layout(78200000,15)
        table=y.schedule(group)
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
    main(**vars(p.parse_args()))
