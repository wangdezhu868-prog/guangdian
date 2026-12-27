"""Fresh-board camera and first-push study. Gather both actions at identical causal prefixes."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from strategy_v2.mini_league_score import read,digest
from strategy_v2.mini_optics import nominal,optics,generated,TARGET,ROOT

# Each step spans 150 ms. A 1-tick lag delays the action, including the first one.
# Angles are fixed, X along the length of the field, aim for the opposite half.
VARIANTS={"original":(0,0,0),"pair":(1,0,0),"lag":(1,1,0),
          "late":(1,1,1),"alternate":(2,1,0),"repeat":(1,1,0)}
ROLES=("ppo","br2","br3","raid")
PLAN={
    "check":(71100000,24,1,ROLES,("original","lag","late","alternate","repeat")),
    "fit":(72100000,120,1,("ppo","raid"),("lag","late")),
    "test":(73100000,20,2,ROLES,tuple(VARIANTS))}
CUT=8
HORIZON=20
DR_SEED=384737


def batches(part):
    start,n,blocks,roles,arms=PLAN[part]
    for d,domain in enumerate(("fixed","noise")):
        if part=="check" and d:
            continue
        for b in range(blocks):
            seed=start+100000*d+n*b
            layout=[(seed+i,r,s) for i in range(n) for r in roles for s in (0,1)]
            yield domain,seed,layout,arms


def play(runner,planes,domain,layout,arms,*,timing=None,delivery=None):
    import torch
    import warp as wp
    from strategy_v2.mini_motion import translated
    from strategy_v2.strategy_trials import RIVALS,GOLD,DomainRandomizationConfig
    from strategy_v2.mini_league_eval import order
    from contextlib import ExitStack
    pairs,sensors,cameras,lag,project=[],[],[],[],[]
    n=len(layout)
    all_games=layout*len(arms)
    for arm in arms:
        if timing is None:
            mode,delay,action=VARIANTS[arm]
            window=(0,400 if delay else 0)
        else:
            mode,lo,hi=timing[arm]
            window,action=(lo,hi),0
        for seed,r,s in layout:
            pairs.append(order((GOLD["ppo"],RIVALS[r]),s))
            sensors.append(order((False,True),s))
            cameras.append(order((mode,0),s))
            lag.append(window)
            project.append(action)
    a=runner.arena
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(a.dev))),optics(runner,cameras,planes):
        ids=torch.arange(a.n,device=runner.device)
        seats=torch.tensor([s for _,_,s in all_games],device=runner.device)
        lo,hi=torch.tensor(lag,device=runner.device).unbind(1)
        shifted=torch.tensor(project,dtype=torch.bool,device=runner.device)
        previous=torch.zeros((a.n,2),device=runner.device)
        cmd=wp.to_torch(a.cmd).view(a.n,2,2)
        health=wp.to_torch(a.health)
        obs=wp.to_torch(runner.obs_gpu)
        meta=wp.to_torch(runner.skills.exec_meta)
        car=wp.to_torch(a.cars_v2)
        active=wp.to_torch(a.active)
        first=torch.full((a.n,2),-1,dtype=torch.int32,device=runner.device)
        same=torch.ones(n,dtype=torch.bool,device=runner.device)
        start=torch.zeros(a.n,dtype=torch.bool,device=runner.device)
        seen=torch.zeros_like(start)
        initial_fix=torch.full((a.n,),-1,dtype=torch.int32,device=runner.device)
        state=wp.to_torch(a.data.qpos)
        velocity=wp.to_torch(a.data.qvel)
        prefix=[]
        def block(arm):
            j=arms.index(arm)*n
            return slice(j,j+n)
        def eq(x,name):
            same.logical_and_((x[block("lag")]==x[block(name)]).reshape(n,-1).all(1))
        original=a.step if delivery is None else delivery(a,ids,seats,arms,n)
        def step():
            t=a._controls
            if "repeat" in arms:
                eq(state,"repeat")
                eq(velocity,"repeat")
                eq(cmd,"repeat")
            if t<=CUT:
                eq(state,"late")
                eq(velocity,"late")
                eq(cmd,"late")
                if t%2==0:
                    captured=obs[ids,seats]
                    eq(captured,"late")
                    prefix.append(captured[block("lag")].clone())
                if t==CUT:
                    start.copy_(active.bool())
                seen.logical_or_(car[ids,seats,6]>.5)
            first.masked_fill_((meta[:,:,5]>.5)&(first<0)&(active[:,None]!=0),t)
            if timing is not None:
                initial_fix.masked_fill_((initial_fix<0)&(car[ids,seats,6]>.5)&(active!=0),t)
            delayed=(lo<=t)&(t<hi)
            out,bad=translated(cmd[ids,seats],.65,shifted if CUT<=t<HORIZON else False)
            health.bitwise_or_(bad.int()*2)
            cmd[ids,seats]=torch.where(delayed[:,None],previous,out)
            previous.copy_(out)
            return original()
        if "step" in vars(a):
            raise ValueError("existing override")
        a.step=step
        try:
            result=runner._run_period([s for s,_,_ in all_games],pairs,golden=True,
                lidar_opponent=sensors,use_default_dr=False,dr_seed=DR_SEED,
                dr_config=None if domain=="fixed" else DomainRandomizationConfig())
        finally:
            del a.step
        if "repeat" in arms:
            eq(state,"repeat")
            eq(velocity,"repeat")
            for key in ("winner","health","valid","score","foul_counts","gold_time","skill_usage","switches"):
                x=result[key]
                if not np.array_equal(x[block("lag")],x[block("repeat")]):
                    raise ValueError("different replica outcome "+key)
        if not same.all().item():
            raise ValueError("different common prefix or replay")
        if not np.array_equal(a._lidar_mask.numpy(),sensors):
            raise ValueError("unexpected lidar")
        if not np.array_equal(a.seeds.numpy(),[s for s,_,_ in all_games]):
            raise ValueError("different seeds")
        for buffer in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay):
            x=buffer.numpy().reshape(len(arms),n,-1)
            if not (x==x[:1]).all():
                raise ValueError("different inputs")
        features=torch.stack(prefix,1).cpu().numpy()
        first,start,seen=(v.cpu().numpy() for v in (first,start,seen))
        if timing is not None:
            initial_fix=initial_fix.cpu().numpy()
    if not np.isfinite(features).all() or features.shape!=(n,5,122):
        raise ValueError("invalid policy input")
    rows=[]
    for j,(s,r,side) in enumerate(all_games):
        rows.append(dict(domain=domain,seed=s,role=r,side=side,arm=arms[j//n],
            valid=int(result["valid"][j]),health=int(result["health"][j]),winner=int(result["winner"][j]),
            seconds=round(float(result["gold_time"][j]),4),alerts=int(result["foul_counts"][j,side].sum()),
            push=int(first[j,side]),opponent=int(first[j,1-side]),active=int(start[j]),
            confirmed=int(seen[j])))
        if timing is not None:
            rows[-1]["first_fix"]=int(initial_fix[j])
    return rows,features


def check_baseline(rows):
    p=ROOT/"results/mini_league/holdout"
    path=p/"standard_fixed_71100000.csv"
    if digest(path)!=read(p/"finished.json")["files"][path.name]:
        raise ValueError("reference digest")
    with path.open(encoding="utf8",newline="") as f:
        ref=[z for z in csv.DictReader(f) if z["arm"]=="old"]
    mine=[z for z in rows if z["arm"]=="original"]
    for x,y in zip(ref,mine,strict=True):
        for k in ("seed","role","side","winner","health","valid","seconds","alerts","first_tick","opp_tick"):
            key={"first_tick":"push","opp_tick":"opponent"}.get(k,k)
            if (x[k]!=str(y[key]) if k=="role" else float(x[k])!=float(y[key])):
                raise ValueError("old run failed "+str((k,x[k],y[key])))
    return len(mine)


def main(part,root):
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner,MODELS
    torch.set_num_threads(1)
    engine=install()
    if not torch.cuda.is_available() or TARGET.read_text("utf8")!=generated():
        raise RuntimeError("missing GPU or generated source")
    planes=nominal()
    sources=[ROOT/(k+".py") for k in ("mini_optics","mini_optics_warp","mini_race_gpu","mini_motion",
        "mini_kernels","match_runner","strategy_trials","skills","belief","obs_builder","opponent_model")]
    sources += [MODELS[k] for k in ("ppo","br2","br3")]
    deps={f.relative_to(ROOT.parent).as_posix():digest(f) for f in sources}
    protocol=dict(engine=engine,device=torch.cuda.get_device_name(),variants=VARIANTS,plans=PLAN,
                  dr_seed=DR_SEED,cut=CUT,horizon=HORIZON,planes=planes,sha256=deps)
    protocol=json.loads(json.dumps(protocol))
    if part!="check":
        baseline=read(root/"check/metadata.json")
        if protocol!=baseline["protocol"] or baseline["reproduced"]!=192:
            raise ValueError("missing validated reference")
    frozen=None
    if part=="test":
        frozen=digest(root/"decision.json")
        if read(root/"decision.json")["training"]!=digest(root/"fit/metadata.json"):
            raise ValueError("fit mismatch")
    dest=root/part
    dest.mkdir(exist_ok=False,parents=True)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    metadata=dict(protocol=protocol,part=part,model=frozen,reproduced=0,files={})
    for domain,seed,layout,arms in batches(part):
        t0=monotonic()
        rows,x=play(runner,planes,domain,layout,arms)
        if part=="check":
            metadata["reproduced"]=check_baseline(rows)
        name=f"{domain}_{seed}"
        csv_path=dest/(name+".csv")
        npz_path=dest/(name+".npz")
        with csv_path.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(npz_path,obs=x)
        for path in (csv_path,npz_path):
            metadata["files"][path.name]=digest(path)
        print(name,len(rows),"valid",sum(r["valid"] for r in rows),
              "prefix",x.shape,"reference",metadata["reproduced"],round(monotonic()-t0,1),flush=True)
    save(dest/"metadata.json",metadata)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=tuple(PLAN))
    p.add_argument("root",type=Path)
    main(**vars(p.parse_args()))
