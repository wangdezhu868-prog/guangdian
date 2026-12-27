"""Split one extra control interval by time window, without changing the action policy."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

from strategy_v2.mini_race_gpu import (generated,TARGET,ROOT,nominal,play,check_baseline,read,
                                         digest,CUT,DR_SEED,ROLES)
from strategy_v2.mini_optics import ground_edges

# (sensor, inclusive first delayed control, exclusive last delayed control)
# The queue stores the previous action even while bypassed.
TIMING={"original":(0,0,0),"pair":(3,0,0),"lag":(3,0,400),"late":(3,0,CUT),
        "boot":(3,0,1),"follow":(3,1,400),"alternate":(4,0,400),"repeat":(3,0,400)}
CHECK=("original","pair","lag","late","repeat")
SEEDS={"fixed":74100000,"noise":74200000}
BLOCKS=3
N=15


def batches():
    for domain,first in SEEDS.items():
        for j in range(BLOCKS):
            seed=first+j*N
            yield domain,seed,layout(seed,N)


def layout(seed,n):
    return [(seed+i,k,s) for i in range(n) for k in ROLES for s in (0,1)]


def main(dest):
    import torch
    from strategy_v2.stable294_guarded import install,guard_layout
    from strategy_v2.paired_review import save
    from strategy_v2.strategy_trials import MatchRunner,MODELS
    engine=install()
    if not torch.cuda.is_available() or TARGET.read_text("utf8")!=generated():
        raise ValueError("GPU or optics")
    planes=nominal()
    base=read(ROOT/"results/mini_race/check/metadata.json")["protocol"]
    files={k:digest(ROOT.parent/k) for k in base["sha256"]}
    for k,v in files.items():
        if v!=base["sha256"][k] and Path(k).stem not in ("mini_race_gpu","mini_optics","mini_optics_warp"):
            raise ValueError("changed trial dependency "+k)
    for k in ("strategy_v2/mini_latency.py","hardware_v3/rival/rig.py","hardware_v3/rival/tracker.py"):
        files[k]=digest(ROOT.parent/k)
    spec=dict(engine=engine,device=torch.cuda.get_device_name(),timing=TIMING,seeds=SEEDS,
              batches=BLOCKS,n=N,dr_seed=DR_SEED,cut=CUT,planes=planes,ground=ground_edges().tolist(),
              sha256=files,models=[MODELS[k].name for k in ("ppo","br2","br3")])
    if (base["planes"]!=json.loads(json.dumps(planes)) or base["engine"]!=json.loads(json.dumps(engine))
            or spec["dr_seed"]!=base["dr_seed"]):
        raise ValueError("changed engine or inputs")
    if dest.exists():
        raise FileExistsError(dest)
    runner=MatchRunner(960,shared_localization=True)
    guard_layout(runner.arena)
    check,_=play(runner,planes,"fixed",layout(71100000,24),CHECK,timing=TIMING)
    count=check_baseline(check)
    if count!=192:
        raise ValueError("failed legacy comparison")
    print("reference",count,flush=True)
    meta=dict(protocol=spec,reproduced=count,files={})
    dest.mkdir(parents=True)
    save(dest/"protocol.json",spec)
    for domain,seed,group in batches():
        start=monotonic()
        rows,_=play(runner,planes,domain,group,tuple(TIMING),timing=TIMING)
        path=dest/f"{domain}_{seed}.csv"
        with path.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        meta["files"][path.name]=digest(path)
        print(path.name,len(rows),"valid",sum(r["valid"] for r in rows),round(monotonic()-start,1),flush=True)
    save(dest/"finished.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    main(**vars(p.parse_args()))
