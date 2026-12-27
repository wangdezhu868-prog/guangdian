"""Independent locked repeat and matched PPO-vs-PPO null trial for solver drift.

One 480-world arena, two new 24-layout blocks. Neither inference nor training
sees the outcomes of previous blocks. Report separately from primary confirmation.
"""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np

from strategy_v2.g5_fit import OUT,ROOT,load_policy,save,read,digest
from strategy_v2.g5_report import verify,need,batch,stats

DEST=OUT/"repeat"
BLOCKS=[("standard",19500000,19518381),("dr",19510024,19518382)]


def null(x):
    return np.full(len(x),-1.)


def freeze():
    DEST.mkdir(parents=True,exist_ok=True)
    m=read(OUT/"confirm"/"manifest.json")
    verify(ROOT.parent,m["sha256"])
    if not (DEST/"plan.json").exists() and list(DEST.glob("*_*.json")):
        raise ValueError("Cannot lock retroactively")
    save(DEST/"plan.json",dict(
        stages=[list(t) for t in BLOCKS],description="Repeat fixed candidate and separately repeat PPO on both arm slots. Estimate actual and no-action paired pure outcomes. Do not add to primary.",
        layouts=24,source_sha=digest(Path(__file__)),confirm_manifest=digest(OUT/"confirm"/"manifest.json"),
        model=digest(OUT/"model.json"),protocol_hashes=m["sha256"]))


def verify_plan():
    m=read(DEST/"plan.json")
    need(m["source_sha"]==digest(Path(__file__)) and m["model"]==digest(OUT/"model.json"),"Plan mismatch")
    need(m["confirm_manifest"]==digest(OUT/"confirm"/"manifest.json"),"Confirmation manifest changed")
    verify(ROOT.parent,m["protocol_hashes"])
    verify(ROOT,read(OUT/"model.json")["inputs"])


def run():
    import torch
    import warp as wp
    from strategy_v2.g5_eval import MatchRunner,N,trial
    verify_plan()
    need((OUT/"confirm"/"summary.json").exists(),"Finish primary validation first")
    need(N==480 and torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>3000*2**20,"Capacity check")
    model=load_policy()
    runner=None
    for i,(tag,seed,drseed) in enumerate(BLOCKS):
        for arm in (["gate","null"] if i==0 else ["null","gate"]):
            dest=DEST/(arm+"_"+tag+".json")
            if dest.exists():
                continue
            t=monotonic()
            print("Start",tag,arm,torch.cuda.get_device_name(),flush=True)
            if runner is None:
                runner=MatchRunner(N,shared_localization=True)
            r=trial(runner,tag,seed,drseed,model if arm=="gate" else null)
            r["seconds"]=round(monotonic()-t,1)
            r["torch_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20,2)
            r["warp_high_mib"]=round(wp.get_mempool_used_mem_high("cuda:0")/2**20,2)
            save(dest,r)
            print("Done",tag,arm,sum(r["valid"]),r["seconds"],flush=True)


def report():
    verify_plan()
    model=load_policy()
    out=dict(inputs={"plan.json":digest(DEST/"plan.json")})
    ds={"gate":[],"null":[]}
    for tag,seed,drseed in BLOCKS:
        for name,policy in (("gate",model),("null",null)):
            path=DEST/(name+"_"+tag+".json")
            out["inputs"][path.name]=digest(path)
            ds[name].append(batch(path,seed,drseed,policy))
        k=ds["gate"][-1]["keep"] & ds["null"][-1]["keep"]
        for key in ds:
            ds[key][-1]["keep"]=k
    for key,rows in ds.items():
        out[key]=stats(rows)
        k=np.stack([r["keep"] for r in rows])
        p=np.stack([r["p"] for r in rows],1)
        time=np.stack([r["time"] for r in rows],1)
        out[key]["result_diff"]=int(((p[1]!=p[0])[k]).sum())
        out[key]["time_diff"]=int(((time[1]!=time[0])[k]).sum())
    out["total"]=sum(t["valid"] for d in ds.values() for t in d)
    out["seconds"]=round(sum(t["seconds"] for d in ds.values() for t in d),1)
    save(DEST/"summary.json",out)
    print(out["total"],out["seconds"],out["gate"]["wins"],out["null"]["wins"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["freeze","run","report"])
    phase=parser.parse_args().phase
    if phase=="freeze":
        freeze()
    elif phase=="run":
        run()
        report()
    else:
        report()
