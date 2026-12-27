"""Matched CUDA evaluation. All comparisons and seeds are fixed before the first test."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

ARMS = ("old","league","old_project","league_project","repeat")
ROLES = ("ppo","br2","br3","raid")
BATCH = 24
DOMAINS = {"fixed":71100000,"noise":71200000}
# n batches per domain, wheel budget, whether the rival is camera + wheel limited
CASES = {"standard":(2,.65,False), "low":(1,.30,False), "peer":(1,.65,True)}


def schedule(case):
    for domain,start in DOMAINS.items():
        for i in range(CASES[case][0]):
            yield domain,start+i*BATCH


def inputs(start):
    return [(start+i,r,s) for i in range(BATCH) for r in ROLES for s in (0,1)]


def order(pair,side):
    return pair[::-1] if side else pair


def run(runner, candidate, case, domain, start, trace=None):
    """Observe executed skill phases for diagnosis only. Policies never receive them."""
    import torch
    import warp as wp
    from strategy_v2.mini_motion import apply_motion
    from strategy_v2.strategy_trials import RIVALS,GOLD,DomainRandomizationConfig

    _,limit,peer=CASES[case]
    layout=inputs(start)
    n=len(layout)
    pairs,sensors,modes=[],[],[]
    for arm in ARMS:
        name=GOLD["ppo"] if arm.startswith("old") else "nn:"+str(candidate)
        for _,r,s in layout:
            pairs.append(order((name,RIVALS[r]),s))
            sensors.append(order((False,not peer),s))
            modes.append(order((2 if arm.endswith("project") else 1, int(peer)),s))
    a=runner.arena
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(a.dev))):
        with apply_motion(a,modes,limit):
            original=a.step
            active=wp.to_torch(a.active)
            skill=wp.to_torch(runner.skills.exec_skill)
            meta=wp.to_torch(runner.skills.exec_meta)
            car=wp.to_torch(a.data.qpos)
            vel=wp.to_torch(a.data.qvel)
            cmd=wp.to_torch(a.cmd).view(a.n,-1)
            first=torch.full((a.n,2),-1,dtype=torch.int32,device=skill.device)
            route=torch.full_like(first,-1)
            opening=torch.full_like(first,-1)
            changed=torch.zeros(n,dtype=torch.bool,device=skill.device)
            seats=torch.tensor([s for _,_,s in layout],device=skill.device)
            ids=torch.arange(n,2*n,device=skill.device)
            obs=wp.to_torch(runner.obs_gpu)
            legal=wp.to_torch(runner.mask_gpu)
            def compare(x):
                changed.logical_or_((x[n:2*n]!=x[-n:]).reshape(n,-1).any(1))
            def watch():
                if trace is not None and a._controls < 80 and a._controls%2 == 0:
                    trace.append((obs[ids,seats],legal[ids,seats],active[n:2*n].clone()))
                if a._controls==0:
                    opening.copy_(skill)
                pushed=(first<0)&(meta[:,:,5]>.5)&(active[:,None]!=0)
                first.masked_fill_(pushed,a._controls)
                torch.where(pushed,skill,route,out=route)
                compare(car)
                compare(vel)
                compare(cmd)
                return original()
            a.step=watch
            out=runner._run_period([s for s,_,_ in layout]*len(ARMS),pairs,golden=True,
                lidar_opponent=sensors,dr_seed=384737,use_default_dr=False,
                dr_config=DomainRandomizationConfig() if domain=="noise" else None)
            compare(car)
            compare(vel)
            compare(first)
            compare(route)
            compare(opening)
            opened,ticks,plans=[u.cpu().numpy() for u in (opening,first,route)]
            same=~changed.cpu().numpy()
        for key in ("winner","score","health","valid","gold_time","switches","foul_counts","skill_usage"):
            v=out[key].reshape(len(ARMS),n,-1)
            same &= (v[1]==v[-1]).all(1)
        for buf in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay,a._lidar_mask):
            x=buf.numpy().reshape(len(ARMS),n,-1)
            if not (x==x[:1]).all():
                raise RuntimeError("arms have different inputs")
        if not np.array_equal(a.seeds.numpy(),[s for s,_,_ in layout]*len(ARMS)):
            raise RuntimeError("board sequence mismatch")
    rows=[]
    for j,(seed,r,s) in enumerate(layout*len(ARMS)):
        rows.append(dict(case=case,domain=domain,seed=seed,role=r,side=s,arm=ARMS[j//n],
            valid=int(out["valid"][j]),health=int(out["health"][j]),winner=int(out["winner"][j]),
            seconds=round(float(out["gold_time"][j]),4),alerts=int(out["foul_counts"][j,s].sum()),
            switches=int(out["switches"][j,s]),opening=int(opened[j,s]),first_tick=int(ticks[j,s]),
            first_skill=int(plans[j,s]),opp_tick=int(ticks[j,1-s]),opp_skill=int(plans[j,1-s]),
            same=int(same[j%n])))
    return rows


def evaluate(train,dest):
    import torch
    from strategy_v2.mini_league import ROOT,digest
    from strategy_v2.stable294_guarded import install,guard_layout
    engine=install()
    from strategy_v2.strategy_trials import MatchRunner,MODELS
    from strategy_v2.paired_review import save
    from strategy_v2.policy_net import load_checkpoint
    torch.set_num_threads(1)
    metadata=json.loads((train/"trained.json").read_text(encoding="utf8"))
    for k,h in metadata["hashes"].items():
        if h!=digest(train/k):
            raise ValueError(k+" changed")
    prior=json.loads((train/"training.json").read_text(encoding="utf8"))
    for f,h in prior["sha256"].items():
        if h!=digest(ROOT.parent/f):
            raise ValueError(f+" changed")
    if json.loads(json.dumps(engine))!=prior["engine"] or min(DOMAINS.values())<=max(b for _,b in prior["seeds"]):
        raise ValueError("engine change or board overlap")
    candidate=train/"mini_gold.pt"
    _,info=load_checkpoint(candidate)
    if info["manifest"]!=digest(train/"training.json") or info["update"]!=prior["updates"]:
        raise ValueError("not the fixed final checkpoint")
    sources=[ROOT/(k+".py") for k in ("mini_league_eval","mini_league_score","strategy_trials","match_runner")]
    sources+=[MODELS[k] for k in ("ppo","br2","br3")]
    protocol=dict(engine=engine, gpu=torch.cuda.get_device_name(),trained=digest(train/"trained.json"),
        sources={p.relative_to(ROOT.parent).as_posix():digest(p) for p in sources},domains=DOMAINS,
        cases=CASES,batch=BATCH,roles=ROLES,arms=ARMS,primary="standard league minus old, paired wins",
        exploratory="opening projection, low and peer, clusters by board, no pooling across cases",
        dr_seed=384737, clock_ms=150)
    lock=dest/"protocol.json"
    if lock.exists():
        if (dest/"finished.json").exists() or json.loads(lock.read_text("utf8"))!=json.loads(json.dumps(protocol)):
            raise ValueError("changed or completed experiment")
    else:
        dest.mkdir(parents=True,exist_ok=False)
        save(lock,protocol)
    runner=MatchRunner(BATCH*len(ROLES)*2*len(ARMS), shared_localization=True)
    guard_layout(runner.arena)
    results={}
    for case in CASES:
        for domain,start in schedule(case):
            path=dest/f"{case}_{domain}_{start}.csv"
            marker=path.with_suffix(".sha256")
            if not (path.exists() and marker.exists() and marker.read_text("ascii")==digest(path)):
                t=monotonic()
                trace=[] if (case,domain,start)==("standard","fixed",DOMAINS["fixed"]) else None
                rows=run(runner,candidate,case,domain,start,trace)
                if trace is not None:
                    np.savez_compressed(dest/"replay.npz",**{
                        k:torch.stack(samples).cpu().numpy()
                        for k,samples in zip(("obs","legal","active"),zip(*trace))})
                with path.open("x",encoding="utf8",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                if not all(r["same"] for r in rows):
                    raise RuntimeError("replica divergence")
                marker.write_text(digest(path),encoding="ascii")
                print(path.name,len(rows),"valid",sum(r["valid"] for r in rows),
                      "elapsed",round(monotonic()-t,1),flush=True)
            results[path.name]=digest(path)
    save(dest/"finished.json",dict(protocol=digest(lock),files=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("dest",type=Path)
    evaluate(**vars(p.parse_args()))
