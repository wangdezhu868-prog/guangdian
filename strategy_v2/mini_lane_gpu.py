"""Whole294 regulation trials with a single local lane decision, isolated from the referee."""
from argparse import Namespace,ArgumentParser
import csv
import ctypes
import gc
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from strategy_v2 import mini_lane as policy
from strategy_v2.mini_lane_motion import motor,clocks
from strategy_v2.mini_dispatch_gpu import check_resources
from strategy_v2.mini_latency import ROOT,digest,read


def fingerprint():
    from strategy_v2.shift294_trial import protocol
    from rival_vision.plate_choice import sources,OUT
    files=[ROOT/(f+".py") for f in ("mini_lane","mini_lane_gpu","mini_lane_motion","mini_motion",
           "mini_whole","mini_duel","mini_gmr","mini_gmr_kernels","mini_kernels","mini_corridor",
           "../rival_vision/plate_lookup","../rival_vision/plate_choice","../rival_vision/push_follow",
           "../rival_vision/push_memory","../vision/detect")]
    files.extend([OUT,*(path for _,path in sources())])
    return {**protocol()["files"],**{str(p.resolve().relative_to(ROOT.parent)).replace(chr(92),"/"):digest(p)
            for p in files}}


def trial(domain,seed,size):
    import torch
    import warp as wp
    from strategy_v2.mini_whole import runner_type
    from strategy_v2.mini_motion import translated
    from strategy_v2.stable294_guarded import guard_layout
    batch=policy.keys(seed,size)
    n=len(batch)
    na=len(policy.ARMS)
    total=n*na
    group=runner_type()(total,shared_localization=True)
    a=group.arena
    guard_layout(a)
    args=Namespace(seed=seed,layouts=size,name=domain,dr=domain=="noise")
    arms=[k for k in policy.ARMS for _ in batch]
    seeds=np.array([s for s,_,_ in batch]*na)
    sides=np.array([s for _,_,s in batch]*na)
    chooser=policy.Push(arms,sides)
    table=clocks(seeds,domain)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(group.dev))):
        group.init(args,[("read",r) for r in policy.ROLES]*na,external=True)
        group.start(size)
        # Whole's inherited trajectory collector allocates a diagnostic tensor only.
        del group.ref
        if not (np.array_equal(a.seeds.numpy(),seeds) and np.array_equal(group.sides,sides)):
            raise RuntimeError("changed sides or seed sequence")
        for x in (a.q0,a._colors,a._values,a.dr_params,a.dr_delay):
            z=x.numpy().reshape(na,n,-1)
            if not np.all(z==z[:1]):
                raise RuntimeError("unpaired initial state")
        dev=group.device
        slots=(group.idx,group.side)
        same=torch.ones((na,n),device=dev,dtype=torch.bool)
        clone=torch.ones(n,device=dev,dtype=torch.bool)
        first=torch.full((na,n),-1,device=dev,dtype=torch.int32)
        copy=policy.ARMS.index("repeat")
        primary=policy.ARMS.index("own")
        def equal(x,command=False):
            v=x.reshape(na,n,-1)
            clone.logical_and_((v[copy]==v[primary]).all(1))
            diff=(v!=v[:1]).any(2)
            if command:
                first.masked_fill_((first<0)&diff,group.t)
            else:
                same.logical_and_((first>=0)|~diff)
        own=wp.to_torch(a.cmd).view(total,2,2)
        pose=wp.to_torch(a.data.qpos)
        velocity=wp.to_torch(a.data.qvel)
        score=wp.to_torch(a.live_score)
        live=torch.empty((800,total,2),dtype=torch.int32,device=dev)
        home=torch.zeros((800,total),dtype=torch.bool,device=dev)
        with motor(group,table) as stats:
            original=a.step
            def act():
                t=group.t
                equal(pose)
                equal(velocity)
                request=own[slots]
                equal(own[group.idx,1-group.side])
                equal(request)
                if t<policy.END+policy.TIMEOUT:
                    # Local-only observation bridge. No truth, previous outcomes or opponent intent.
                    det=None
                    if policy.fresh(t) and t<policy.END:
                        det=wp.to_torch(a.detections)[slots].cpu().numpy()
                    command=chooser.step(t,wp.to_torch(a.cars_v2)[slots].cpu().numpy(),
                                         request.cpu().numpy(),det)
                    request=torch.as_tensor(command,device=dev)
                    group.prev_cmd[group.player]=request
                    own[slots]=request
                equal(request,True)
                wire,bad=translated(request,.65)
                wp.to_torch(a.health).bitwise_or_(bad.int()*2)
                own[slots]=wire
                original()
                # Audit-only storage, never read during action selection.
                live[t]=score.gather(1,group.order)
                home[t]=(torch.where(group.side==0,pose[group.idx,0],3.-pose[group.idx,2])<=.70)&(
                    (pose[group.idx,2*group.side+1]-1.).abs()<=.2665)
            with patch.object(a,"step",act):
                for t in range(800):
                    group.tick(t)
            if chooser.active or len(group.sequence)!=6:
                raise RuntimeError("incomplete decision history")
        group.result()
        for x in (a.settled_q,a.foul_counts,a.score,a.health,a.winner,stats):
            equal(wp.to_torch(x))
        if not (same.all().item() and clone.all().item()):
            raise RuntimeError("pre-intervention or replica drift")
        live,home,first=live.cpu().numpy(),home.cpu().numpy(),first.cpu().numpy().ravel()
        win,final,health,valid,fouls,info,delay=[x.numpy().copy() for x in
            (a.winner,a.score,a.health,a.valid,a.foul_counts,stats,a.dr_delay)]
        # Independent score recount only after the settled state is frozen.
        p=a.settled_q.numpy()[:,4:].reshape(total,32,3)
        x,y=p[:,:,0],p[:,:,1]
        band=(y>.7335)&(y<1.2665)
        c,v=a._colors.numpy(),a._values.numpy()
        for s,(lo,hi) in enumerate(((.0335,.3665),(2.6335,2.9665))):
            exp=(v*band*(c==s+1)*(x>lo)*(x<hi)).sum(1)
            if np.any((exp!=final[:,s])&(valid!=0)):
                raise RuntimeError("settled score mismatch")
    rows=[]
    for i,(board,role,s) in enumerate(batch*na):
        report=chooser.log[i]
        tick=report["start"]
        # Use the pre-action score and the score 54 controls later. At no opportunity use -1.
        def score_at(q,team):
            return -1 if tick<0 else int(live[tick+q-1,i,team]) if tick+q>0 else 0
        reached=np.flatnonzero(home[tick:tick+policy.LOOK,i]) if tick>=0 else []
        rows.append(dict(domain=domain,seed=board,role=role,side=s,arm=arms[i],
           valid=int(valid[i]),health=int(health[i]),delay=int(delay[i]),winner=int(win[i]),
           own=int(final[i,s]),opponent=int(final[i,1-s]),first=int(first[i]),
           before=score_at(0,0),other_before=score_at(0,1),after=score_at(policy.LOOK,0),
           other_after=score_at(policy.LOOK,1),return_ticks=int(reached[0])+1 if len(reached) else -1,
           ram=int(fouls[i,s,0]),pin=int(fouls[i,s,1]),resets=int(fouls[i,s,2]),
           turns=int(info[i,1]),risk=int(info[i,3]),press=int(info[i,5]),
           delivered=int(info[i,6]),steps=int(info[i,8]),**report))
    for j in range(n):
        group_rows=rows[j::n]
        if any(r["first"]!=r["changed"] for r in group_rows):
            raise RuntimeError("unexplained request divergence")
        if any(len({r[k] for r in group_rows})>1 for k in
                ("start","n","matched","delay","before","other_before")):
            raise RuntimeError("unequal observations")
        if any(chooser.sample.get(j)!=chooser.sample.get(j+k*n) for k in range(1,na)):
            raise RuntimeError("different observed decision packet")
    return rows,[chooser.sample.get(i) for i in range(n)]


def main(dest,resume=False,smoke=False):
    print("start",check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<4*1024**3:
        raise RuntimeError("insufficient GPU")
    torch.cuda.set_per_process_memory_fraction(.42)
    from strategy_v2.stable294_guarded import install
    from strategy_v2.paired_review import save
    engine=install()
    policy.bank()
    jobs=[("noise",92666000)] if smoke else list(policy.batches())
    size=2 if smoke else policy.SIZE
    meta=dict(engine=engine,device=torch.cuda.get_device_name(),files={},sha256=fingerprint(),
              size=size,jobs=jobs,primary=policy.PRIMARY,arms=policy.ARMS,roles=policy.ROLES,
              seconds=120,late=[102,105,111],wheel=.65,dr_seed=3843,one_shot=True,look=policy.LOOK)
    meta=json.loads(json.dumps(meta))
    if dest.exists()!=resume or (dest/"finished.json").exists():
        raise ValueError("expected new or unfinished directory")
    if resume:
        if read(dest/"protocol.json")!=meta:
            raise ValueError("different design")
    else:
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    for d,b in jobs:
        path=dest/f"{d}_{b}.csv"
        stamp=path.with_suffix(".json")
        if stamp.exists():
            if read(stamp)["sha256"]!=digest(path):
                raise ValueError("incomplete batch")
        else:
            if path.exists():
                raise ValueError("unverified CSV")
            start=monotonic()
            gc.collect()
            torch.cuda.empty_cache()
            if not ctypes.WinDLL("kernel32").K32EmptyWorkingSet(ctypes.c_void_p(-1)):
                raise ctypes.WinError()
            print(d,b,"available",check_resources(),flush=True)
            with torch.no_grad():
                rows,inputs=trial(d,b,size)
            with path.open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            save(stamp,dict(sha256=digest(path),observations=inputs))
            print(len(rows),"games",sum(r["valid"] for r in rows),"valid",
                  sum(r["first"]>=0 for r in rows),"changed",round(monotonic()-start,2),"s",flush=True)
        meta["files"][path.name]=digest(path)
        meta["files"][stamp.name]=digest(stamp)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    main(**vars(parser.parse_args()))
