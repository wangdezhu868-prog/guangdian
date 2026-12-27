"""Counterfactual avoidance controls. Uses the full camera stream in all arms."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from strategy_v2 import mini_signal as s
from strategy_v2.mini_signal import base,g,ROOT,layout,digest,read

SEEDS={"fixed":78100000,"noise":78200000}
ARMS=("lag","late","approach","refresh","zero","zero_stop","zero_approach","zero_refresh")
TIMING={a:(3,0,0) for a in ARMS}
PAIRS=(("late","lag"),("approach","lag"),("refresh","lag"),
       ("zero_stop","zero"),("zero_approach","zero"),("zero_refresh","zero"),("zero","lag"))
REFERENCE=ROOT/"results/mini_signal"


def batches():
    for d,first in SEEDS.items():
        for j in range(s.BLOCKS):
            b=first+j*s.COUNT
            yield d,b,layout(b,s.COUNT)


def schedule(group):
    rows=[]
    for b,_,_ in group:
        d=next(k for k,x in SEEDS.items() if x<=b<x+60)
        beat,driver=g.phase(g.SEEDS[d]+b-SEEDS[d])
        step=(g.timeline(g.costs(b),beat,driver,True)+4999)//5000
        rows.append([1,((driver+4999)//5000)%2,*step])
    table=np.tile(np.asarray(rows,dtype=np.int32),(8,1))
    table[len(group)*4:,0]=2
    return table


def run(runner,planes,domain,group,table):
    import warp as wp
    from strategy_v2.mini_yield_kernel import on_obstacle
    hooks=[]
    skills=runner.skills
    if "execute" in vars(skills):
        raise ValueError("conflicting controller hook")
    def attach(a,ids,seats,arms,n):
        step=base.delivery(table,True,a,ids,seats,arms,n)
        side=wp.from_torch(seats.int().contiguous())
        log=wp.zeros((a.n,5),dtype=int,device=a.dev)
        original=skills.execute
        def execute(cars,kin,ticks,active,mask,chosen,switch,cmd):
            result=original(cars,kin,ticks,active,mask,chosen,switch,cmd)
            wp.launch(on_obstacle,a.n,[a._controls,n,side,cars,kin,ticks,active,mask,skills.exec_skill,
                      skills.exec_phase,skills.exec_route,skills.exec_meta,cmd,log],device=a.dev)
            return result
        hooks.append((step,log))
        skills.execute=execute
        return step
    try:
        rows=base.play(runner,planes,domain,group,ARMS,timing=TIMING,delivery=attach)[0]
    finally:
        if hooks:
            del skills.execute
    step,log=hooks.pop()
    a=runner.arena
    penalties=a.foul_counts.numpy()[np.arange(a.n),[r["side"] for r in rows]]
    for row,z,m,dr,f in zip(rows,log.numpy(),step.counts.numpy(),a.dr_delay.numpy(),penalties,strict=True):
        if z[4] or sum(f)!=row["alerts"]:
            raise ValueError("obstacle or referee counters disagree")
        row.update(dr=int(dr),ram=int(f[0]),pin=int(f[1]),reset=int(f[2]),reversals=int(m[1]),
                   touch_ticks=int(m[2]),risk_ticks=int(m[3]),press_peak=int(m[5]),changes=int(m[6]),
                   steps=int(m[8]),events=int(z[0]),trigger=int(z[1]) if z[0] else -1,
                   skill_trigger=int(z[2]) if z[0] else -1,visible_trigger=int(z[3]) if z[0] else -1)
    for fields in ("trigger","skill_trigger","visible_trigger","first_fix"):
        x=np.array([r[fields] for r in rows]).reshape(2,4,len(group))
        if not np.array_equal(x,np.repeat(x[:,:1],4,axis=1)):
            raise ValueError("different first event "+fields)
    return rows


def verify(rows):
    p=REFERENCE/"noise_77200000.csv"
    if read(REFERENCE/"finished.json")["files"][p.name]!=digest(p):
        raise ValueError("unverified reference")
    with p.open(encoding="utf8",newline="") as f:
        ref=[r for r in csv.DictReader(f) if r["arm"] in ("lag","zero")]
    new=[r for r in rows if r["arm"] in ("lag","zero")]
    if len(new)!=240:
        raise ValueError("reference length")
    for a,b in zip(ref,new,strict=True):
        if any(a[k]!=str(b[k]) for k in a if k in b):
            raise ValueError("baseline changed")
    return len(new)


def main(dest,restart=False):
    print("available MiB",base.check_resources(startup=True),flush=True)
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    engine,planes=install(),base.nominal()
    old=read(REFERENCE/"protocol.json")
    deps=dict(old["sha256"])
    for k,h in deps.items():
        if digest(ROOT.parent/k)!=h:
            raise ValueError("changed source "+k)
    for p in ("mini_yield.py","mini_yield_kernel.py"):
        deps["strategy_v2/"+p]=digest(ROOT/p)
    meta=dict(device=torch.cuda.get_device_name(),engine=engine,planes=planes,sha256=deps,
              reference=digest(REFERENCE/"protocol.json"),dr_seed=base.DR_SEED,seeds=SEEDS,arms=ARMS,
              comparisons=PAIRS,schedule={str(b):g.stamp(schedule(rows)) for _,b,rows in batches()},files={},verified=240)
    meta=json.loads(json.dumps(meta))
    if any(meta[k]!=old[k] for k in ("engine","planes","dr_seed")) or restart!=dest.exists():
        raise ValueError("changed engine or destination")
    paths=[dest/f"{d}_{b}.csv" for d,b,_ in batches()]
    if restart:
        base.resume(dest,meta,paths)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    if not restart:
        group=layout(77200000,s.COUNT)
        print("matched",verify(run(runner,planes,"noise",group,s.schedule(group))),flush=True)
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for (d,b,group),p in zip(batches(),paths,strict=True):
        if p.name in meta["files"]:
            continue
        start=monotonic()
        rows=run(runner,planes,d,group,schedule(group))
        with p.open("x",encoding="utf8",newline="") as f:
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
