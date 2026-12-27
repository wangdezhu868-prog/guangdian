"""Factorial GPU diagnosis on the SAME boards. No tuning, no physical device settings."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from strategy_v2.mini_league_eval import inputs,order,DOMAINS,BATCH,ROLES
from strategy_v2.mini_league_score import digest,read

# (candidate speed, rival speed with None meaning original arena only, rival tracking)
SPEED={str(i):(i/100,None,True) for i in (30,40,50,60,65)}
SENSORS={"repeat":(.65,None,True),"wheels":(.65,.65,True),"camera":(.65,None,False),
         "both":(.65,.65,False),"slow_pair":(.30,.30,False)}
BLOCKS={"speed":SPEED,"sensors":SENSORS}


def run(runner,design,domain):
    import torch
    import warp as wp
    from strategy_v2.mini_motion import translated
    from strategy_v2.strategy_trials import RIVALS,GOLD,DomainRandomizationConfig

    layout=inputs(DOMAINS[domain])
    n=len(layout)
    pairs,sensors=[],[]
    for _,_,lidar in design.values():
        for _,role,side in layout:
            pairs.append(order((GOLD["ppo"],RIVALS[role]),side))
            sensors.append(order((False,lidar),side))
    a=runner.arena
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(a.dev))):
        seq=torch.arange(a.n,device=runner.device)
        side=torch.tensor([s for _,_,s in layout]*len(design),device=runner.device)
        raw=wp.to_torch(a.cmd).view(a.n,2,2)
        active=wp.to_torch(a.active)
        health=wp.to_torch(a.health)
        first=wp.to_torch(runner.skills.exec_meta)
        push=torch.full((a.n,),-1,device=runner.device,dtype=torch.int32)
        live=torch.zeros_like(push)
        saturation=torch.zeros_like(push)
        speeds=torch.zeros_like(push,dtype=torch.float64)
        # Only the candidate's first three seconds. Counts describe allocation, not traction.
        if "step" in vars(a):
            raise RuntimeError("unexpected control override")
        original=a.step
        def step():
            phase=(active!=0)&(push<0)&(first[seq,side,5]>.5)
            push.masked_fill_(phase,a._controls)
            for j,(budget,rival,_) in enumerate(design.values()):
                part=slice(n*j,n*(j+1))
                ids,seats=seq[part],side[part]
                requested=raw[ids,seats]
                allocated,bad=translated(requested,budget)
                raw[ids,seats]=allocated
                if rival is not None:
                    target,err=translated(raw[ids,1-seats],rival)
                    raw[ids,1-seats]=target
                    bad|=err
                health[part].bitwise_or_(bad.int()*2)
                if a._controls<20:
                    use=active[part]!=0
                    live[part]+=use.int()
                    saturation[part]+=(use&(requested.double().abs().sum(1)>budget-.002)).int()
                    speeds[part]+=torch.linalg.vector_norm(allocated.double(),dim=1)*use
            return original()
        a.step=step
        try:
            result=runner._run_period([s for s,_,_ in layout]*len(design),pairs,golden=True,
                lidar_opponent=sensors,dr_seed=384737,use_default_dr=False,
                dr_config=DomainRandomizationConfig() if domain=="noise" else None)
        finally:
            del a.step
        for buf in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay):
            x=buf.numpy().reshape(len(design),n,-1)
            if not (x==x[:1]).all():
                raise ValueError("different inputs")
        if not np.array_equal(a._lidar_mask.numpy(),sensors):
            raise ValueError("sensor assignment")
        t,count,limited,avg=[x.cpu().numpy() for x in (push,live,saturation,speeds/live.clamp_min(1))]
    rows=[]
    for j,(seed,r,s) in enumerate(layout*len(design)):
        rows.append(dict(domain=domain,seed=seed,role=r,side=s,variant=list(design)[j//n],
            valid=int(result["valid"][j]),health=int(result["health"][j]),winner=int(result["winner"][j]),
            seconds=round(float(result["gold_time"][j]),4),alerts=int(result["foul_counts"][j,s].sum()),
            first_tick=int(t[j]),live=int(count[j]),limited=int(limited[j]),allocated_mm_s=round(1000*avg[j],3)))
    return rows


def evaluate(holdout,dest):
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner,MODELS
    from strategy_v2.mini_league import ROOT
    torch.set_num_threads(1)
    engine=install()
    prior=read(holdout/"protocol.json")
    if json.loads(json.dumps(engine))!=prior["engine"] or any(
        digest(ROOT.parent/f)!=h for f,h in prior["sources"].items()):
        raise ValueError("prior experiment changed")
    dest.mkdir(exist_ok=False,parents=True)
    protocol=dict(gpu=torch.cuda.get_device_name(),blocks=BLOCKS,domains=DOMAINS,batch=BATCH,
        roles=ROLES,control=digest(holdout/"finished.json"),engine=engine,
        source=digest(Path(__file__)),motion=digest(ROOT/"mini_motion.py"),policy=digest(MODELS["ppo"]))
    save(dest/"protocol.json",protocol)
    runner=MatchRunner(BATCH*len(ROLES)*2*len(SPEED),shared_localization=True)
    guard_layout(runner.arena)
    files={}
    for group,design in BLOCKS.items():
        for domain in DOMAINS:
            start=monotonic()
            rows=run(runner,design,domain)
            path=dest/f"{group}_{domain}.csv"
            with path.open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            files[path.name]=digest(path)
            print(path.name,len(rows),"valid",sum(r["valid"] for r in rows),
                  "elapsed",round(monotonic()-start,1),flush=True)
    save(dest/"finished.json",dict(protocol=digest(dest/"protocol.json"),files=files))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("holdout",type=Path)
    p.add_argument("dest",type=Path)
    evaluate(**vars(p.parse_args()))
