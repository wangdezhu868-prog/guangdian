"""Recount matched command scheduling trials with stratified board bootstrap."""
from argparse import ArgumentParser
from pathlib import Path
import json

from strategy_v2.mini_dispatch_gpu import (ARMS,TIMING,STARTS,COUNT,BLOCKS,batches,offsets,
                                             REFERENCE,read,digest)
from strategy_v2.mini_race_fit import load_batch
from strategy_v2.mini_race_score import compare
from strategy_v2.mini_latency_score import summary,check_fix_times

PAIRS=(("ready5","periodic5"),("ready20","periodic20"),("periodic5","pair"),
       ("ready5","pair"),("lag","pair"))


def score(dest):
    meta=read(dest/"finished.json")
    lock=read(dest/"protocol.json")
    if (dict(meta,files={})!=lock or meta["base"]!=digest(REFERENCE/"protocol.json")
            or meta["cycle"]!={k:v[:4].tolist() for k,v in offsets().items()} or meta["verified"]!=480
            or meta["seeds"]!=STARTS or meta["timing"]!=json.loads(json.dumps(TIMING)) or
            (meta["blocks"],meta["count"])!=(BLOCKS,COUNT)):
        raise ValueError("unexpected protocol")
    rows,keys=[],[]
    starts=0
    for domain,seed,layout in batches():
        path=dest/f"{domain}_{seed}.csv"
        if (digest(path)!=meta["files"][path.name] or
                read(path.with_suffix(".json"))!={"sha256":meta["files"][path.name]}):
            raise ValueError("bad digest")
        for r,k in zip(load_batch(path,domain,layout,ARMS),layout,strict=True):
            starts+=1
            if not all(z["valid"] for z in r.values()):
                continue
            check_fix_times(r)
            keys.append((domain,*k))
            rows.append(r)
    if not rows or len(set(keys))!=len(rows):
        raise ValueError("empty or duplicate trials")
    return dict(starts=starts,boards=len({k[1] for k in keys}),invalid=starts-len(rows),
                totals=summary(rows,ARMS),paired={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in PAIRS},
                domains={d:summary([r for k,r in zip(keys,rows) if k[0]==d],ARMS) for d in STARTS},
                roles={role:summary([r for k,r in zip(keys,rows) if k[2]==role],ARMS)
                       for role in sorted({k[2] for k in keys})})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    data=score(args.dest)
    out=args.dest/"score.json"
    if args.save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    elif out.exists() and data!=read(out):
        raise ValueError("archived result differs")
    print(json.dumps(dict(data,domains=None,roles=None),indent=2))
