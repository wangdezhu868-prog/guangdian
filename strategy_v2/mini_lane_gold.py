"""Two independently reseeded golden periods per start. Never reuse a regulation pose."""
from argparse import ArgumentParser
import csv
import ctypes
import gc
import json
from pathlib import Path
from time import monotonic

from strategy_v2 import mini_lane as p
from strategy_v2.mini_lane_score import check, read, digest, ROOT, DEST
from strategy_v2.mini_lane_motion import clocks

OFFSETS=(2000000,3000000)
ARMS=("lag","late")  # Identical settings for the two named slots in the existing race harness.
SIZE=p.SIZE*p.BLOCKS


def jobs():
    return [(d,s+delta) for d,s in p.START.items() for delta in OFFSETS]


def inputs():
    return {x.name:digest(x) for x in (ROOT/(k+".py") for k in (
            "mini_lane_gold","mini_lane_motion","mini_lane","mini_gmr","mini_gmr_gpu",
            "mini_gmr_kernels","mini_race_gpu","mini_motion","mini_optics","strategy_trials"))}


def trial(runner,planes,domain,first):
    from strategy_v2 import mini_gmr_gpu as base
    group=p.keys(first,SIZE)
    table=clocks([s for s,_,_ in group]*len(ARMS),domain)[:,:402].copy()
    hooks=[]
    def attach(*args):
        hooks.append(base.delivery(table,True,*args))
        return hooks[-1]
    timing={arm:(3,0,0) for arm in ARMS}
    rows=base.play(runner,planes,domain,group,ARMS,timing=timing,delivery=attach)[0]
    for row,counts in zip(rows,hooks[0].counts.numpy(),strict=True):
        row.update(steps=int(counts[8]),press=int(counts[5]),turns=int(counts[1]))
    same(rows)
    return rows


def same(rows):
    n=len(rows)//2
    for a,b in zip(rows[:n],rows[n:],strict=True):
        check(a["arm"]==ARMS[0] and b["arm"]==ARMS[1] and a==dict(b,arm=ARMS[0]),
              "different tiebreak replica")


def main(dest,resume=False):
    from strategy_v2.mini_dispatch_gpu import check_resources
    print("available MiB",check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=4*1024**3,"GPU busy")
    torch.cuda.set_per_process_memory_fraction(.42)
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner
    from strategy_v2.mini_race_gpu import nominal, DR_SEED
    engine=install()
    planes=nominal()
    ref=dest.parent/"matches"/"finished.json"
    check(read(ref)["engine"]==json.loads(json.dumps(engine)),"different engine")
    meta=dict(engine=engine,device=torch.cuda.get_device_name(),files={},sha256=inputs(),
              boards=SIZE,offsets=OFFSETS,arms=ARMS,seconds=60,mode=3,planes=planes,dr_seed=DR_SEED,
              jobs=jobs(),regulation=digest(ref))
    meta=json.loads(json.dumps(meta))
    check(dest.exists()==resume and not (dest/"finished.json").exists(),"expected new or unfinished run")
    if resume:
        check(read(dest/"protocol.json")==meta,"changed protocol")
    else:
        dest.mkdir(parents=True)
        save(dest/"protocol.json",meta)
    runner=MatchRunner(SIZE*len(p.ROLES)*2*len(ARMS),shared_localization=True)
    guard_layout(runner.arena)
    for domain,seed in jobs():
        path=dest/f"{domain}_{seed}.csv"
        stamp=path.with_suffix(".json")
        if stamp.exists():
            check(read(stamp)==dict(sha256=digest(path)),"bad prior stamp")
        else:
            check(not path.exists(),"incomplete batch")
            start=monotonic()
            gc.collect()
            torch.cuda.empty_cache()
            if not ctypes.WinDLL("kernel32").K32EmptyWorkingSet(ctypes.c_void_p(-1)):
                raise ctypes.WinError()
            print(domain,seed,check_resources(),flush=True)
            with torch.no_grad():
                rows=trial(runner,planes,domain,seed)
            with path.open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            save(stamp,dict(sha256=digest(path)))
            print(len(rows),"games",sum(r["valid"] for r in rows),"valid",
                  round(monotonic()-start,2),"s",flush=True)
        meta["files"][path.name]=digest(path)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=DEST.parent/"gold")
    cli.add_argument("--resume",action="store_true")
    main(**vars(cli.parse_args()))
