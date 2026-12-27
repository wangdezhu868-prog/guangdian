"""Frozen G16 registry and explicit opt-in CUDA collection. CPU by default."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import re
from strategy_v2.g15_plan import ROOT,read,save,checked,digest,LAYOUTS,RIVALS_,ARMS,N
from strategy_v2.g16_live import OUT

SEED=31_710_000
DR=31_719_003
TAGS=("main_A","main_B","random_A","random_B")
LOCK=("g16_run.py","g16_eval.py","g16_live.py","g16_fit.py","g15_audit.py","g15_live.py","g15_extra.py",
    "g12_gpu.py","g12_audit.py","g12_report.py","g9_gpu.py","g9_design.py","mini_geometry.py","arena_v2.py",
    "match_runner.py","exit_rollout.py","results/g11_audit/mirror.py")


def lock():
    fit=read(OUT/"fit.json")
    spec=read(OUT/"training.json")
    checked(digest(OUT/"training.json")==fit["registry"] and fit["control"]==digest(OUT/"base.npz")
            and fit["oof"]==digest(OUT/"oof.npz"),"Changed fit")
    for f,h in spec["code"].items():
        checked(digest(ROOT/f)==h,f)
    for f,h in {**fit["weights"],**spec["data"]}.items():
        checked(digest(OUT.parent/f)==h,f)
    test=set(range(SEED,SEED+LAYOUTS))
    checked(test.isdisjoint(fit["boards"]),"Training collision")
    for s in read(OUT.parent/"g13"/"plan.json")["seeds"].values():
        checked(test.isdisjoint(range(s,s+LAYOUTS)),"Other gold study")
    control={k:digest(OUT.parent/"g15"/k) for k in ("fit.json","extra.json","keep.npz","extra.npz")}
    cfg=dict(seed=SEED,dr=DR,batches=list(TAGS),rivals=list(RIVALS_),arms=list(ARMS),batch=N,layouts=LAYOUTS,
      sources={f:digest(ROOT/f) for f in LOCK},weights=digest(OUT/"fit.json"),controls=control,
      primary="Robust vs PPO, all starts, per-start minimum of two win deltas. Pass means neither benefit nor penalty. Aggregate paired by 48 base layouts, 16384 percentile draws. Veto if estimated worst flag increase positive or estimated lower advantage <=.02. Only t20.",
      secondary="Report individual PPO, repeat on requests, actual per-start upper flag difference, mean heads, no explicit path, no risk gate, G11 vision, G15 controls. No search or replacement.",
      integrity="Old G15 format. Healthy in every branch/domain/variant of entire layout. Verify both score rectangles, 294 mm, camera only, same active prefix and actions with G15 validator. Report raw PPO versus replay across all starts separately.",
      engine="Optional process-only injection. Hash engine and callback return before collecting first frame. Never mix engines.",
      review="No automatic promotion. For further review require all 48 layouts, primary lower 95% >0, positive in both domains/colors/mirrors and raid+buzzer combined, worst per-start risk sum <=0.")
    save(OUT/"plan.json",cfg)
    return digest(OUT/"plan.json")


def patch_meta(entry):
    if not entry:
        return dict(entry=None,sha256=None)
    m=re.fullmatch(r"strategy_v2\.([a-zA-Z][A-Za-z0-9_]*):([a-zA-Z][A-Za-z0-9_]*)",entry)
    checked(m is not None,"Use a local strategy_v2.module:callable")
    return dict(entry=entry,sha256=digest(ROOT/(m[1]+".py")))


def collect(entry):
    from importlib import import_module
    from tempfile import TemporaryDirectory
    from time import monotonic
    import numpy as np
    protocol=lock()
    checked(read(OUT/"preflight.json")["protocol"]==protocol,"Preflight missing")
    inj=patch_meta(entry)
    info={}
    if entry:
        name,fn=entry.split(":")
        info=getattr(import_module(name),fn)()
        checked(isinstance(info,dict) and patch_meta(entry)==inj,"Invalid patch provenance")
    save(OUT/"engine.json",dict(protocol=protocol,patch=inj,settings=info))
    import torch
    import warp as wp
    import strategy_v2.g9_gpu as backend
    from strategy_v2.g12_gpu import G12
    from strategy_v2.mini_geometry import install
    backend.DR=DR
    save(OUT/"geometry.json",install())
    checked(torch.cuda.is_available(),"CUDA required")
    engine=digest(OUT/"engine.json")
    runner=None
    for tag in TAGS:
        p=OUT/(tag+".npz")
        log=p.with_suffix(".json")
        if log.exists():
            prev=read(log)
            checked(prev["engine"]==engine and prev["protocol"]==protocol and prev["digest"]==digest(p),"Changed batch")
            continue
        checked(not p.exists(),"Incomplete "+tag)
        start=monotonic()
        if runner is None:
            checked(torch.cuda.mem_get_info()[0]>2300*2**20,"Insufficient free memory")
            print("G16",torch.cuda.get_device_name(),info,flush=True)
            runner=G12(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            z=runner.collect(tag,SEED)
        if "mask" in info:
            checked(int(runner.arena.sim.opt.deterministic)==int(info["mask"]),"Patch not applied")
        with TemporaryDirectory(dir=OUT) as tmp:
            q=Path(tmp)/p.name
            np.savez_compressed(q,**z)
            checked(not p.exists(),"Existing array")
            q.rename(p)
        data=dict(engine=engine,protocol=protocol,tag=tag,seed=SEED,digest=digest(p),
             device=torch.cuda.get_device_name(),seconds=round(monotonic()-start,2),
             torch_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
             warp_high_mib=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2))
        save(log,data)
        print(data,flush=True)


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    for action in ("prepare","collect","cuda-worker"):
        group.add_argument("--"+action,action="store_true")
    ap.add_argument("--patch",default="")
    args=ap.parse_args()
    if args.cuda_worker:
        return collect(args.patch)
    cwd=ROOT.parent
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONUTF8="1")
    cmd=[sys.executable,"-B","-u","-m"]
    if args.collect:
        subprocess.run(cmd+["strategy_v2.g16_run","--cuda-worker","--patch",args.patch],env=env,cwd=cwd,check=True)
    env["CUDA_VISIBLE_DEVICES"]=""
    subprocess.run(cmd+["strategy_v2.g16_eval"]+(["--prepare"] if args.prepare else []),env=env,cwd=cwd,check=True)


if __name__=="__main__":
    main()
