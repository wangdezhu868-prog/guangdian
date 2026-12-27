"""Read-only recount of controller samples up to and including the first goal."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from . import mini_gmr as g,mini_gmr_score as ga
from . import mini_signal,mini_signal_score,mini_yield,mini_yield_score
from . import mini_cross,mini_cross_score,mini_plan,mini_plan_score,mini_plan_verify
from .mini_latency import ROOT,digest,read


KERNEL="e6fa7f27021764578d327becc0dda8b47054817c3859af16e0265ca5423d77b7"
DELIVERY="1aa5753d8889404d6badd138fb09c12d7f62b56829a92611b14f53b4f9a5a7b3"
SOURCES=(
    ("mini_gmr",g,ga.verify_protocol),
    ("mini_signal",mini_signal,mini_signal_score.protocol),
    ("mini_yield",mini_yield,mini_yield_score.protocol),
    ("mini_cross",mini_cross,mini_cross_score.protocol),
    ("mini_routes",mini_plan,mini_plan_score.protocol),
)
REPLICATION="mini_replication/matches"
EXAMPLE=("mini_gmr","fixed",76100000,"ppo",0,"lag")
KEYS=("archive","domain","seed","role","side","arm")


def correct(steps,dr,changes,reversals,offsets):
    """Map one archived row to its in-window arrivals and reversal bounds.

    offsets are zero-based by original decision. A one-period transport delay
    shifts the source index, never the source's within-period arrival phase.
    """
    if (not all(type(n) is int for n in (steps,dr,changes,reversals))
            or not 1<=steps<=30*len(offsets) or dr not in (0,1)):
        raise ValueError("invalid horizon or delay")
    t,last=divmod(steps-1,30)
    source=t-dr
    if changes!=source+1 or not 0<=reversals<=max(0,changes-1):
        raise ValueError("inconsistent legacy counters")
    arrival=None
    if source>=0:
        raw=offsets[source]
        if not isinstance(raw,(int,np.integer)) or not 0<=raw<30:
            raise ValueError("invalid sample step")
        arrival=int(raw)
    # apply(k) -> physics(k) -> observe(k), hence k==last is still in play.
    removed=int(arrival is not None and arrival>last)
    accepted=changes-removed
    lo=max(0,reversals-removed)
    hi=min(reversals,max(0,accepted-1))
    return dict(steps=steps,dr=dr,period=t,period_steps=last+1,source=source,
                arrival=arrival,post_goal=removed,old_changes=changes,arrivals=accepted,
                old_reversals=reversals,reversals_min=lo,reversals_max=hi)


def _summand(row):
    return dict(records=1,post_goal=row["post_goal"],
                old_changes=row["old_changes"],arrivals=row["arrivals"],
                old_reversals=row["old_reversals"],reversals_min=row["reversals_min"],
                reversals_max=row["reversals_max"],
                ambiguous_reversals=int(row["reversals_min"]!=row["reversals_max"]),
                reversal_games_min=int(row["reversals_min"]>0),
                reversal_games_max=int(row["reversals_max"]>0))


def _audit(name,module,verify,details):
    root=ROOT/"results"/name
    meta=verify(root)
    if (meta["sha256"]["strategy_v2/mini_gmr_kernels.py"]!=KERNEL or
            meta["sha256"]["strategy_v2/mini_gmr_gpu.py"]!=DELIVERY):
        raise ValueError("unknown legacy implementation")
    total=Counter()
    by_arm={k:Counter() for k in module.ARMS}
    seen=set()
    for domain,batch,group in module.batches():
        path=ga.verify_file(root,meta,f"{domain}_{batch}.csv")
        games=ga.load_batch(path,domain,group,module.ARMS)
        table=module.schedule(group)
        if (table.shape!=(len(group)*len(module.ARMS),402) or
                g.stamp(table)!=meta["schedule"][str(batch)] or
                not np.isin(table[:,0],(0,1,2)).all() or
                np.any((table[:,2:]<0)|(table[:,2:]>=30)) or
                np.any(table[:,2:]%2!=table[:,1:2])):
            raise ValueError("unknown or misaligned controller schedule")
        for i,((seed,role,side),game) in enumerate(zip(group,games,strict=True)):
            key=(domain,seed,role,side)
            if key in seen or (domain=="fixed" and game["lag"]["dr"]):
                raise ValueError("duplicate start or unexpected delay")
            seen.add(key)
            for j,arm in enumerate(module.ARMS):
                z=game[arm]
                ga.check_counters(z)
                if not z["valid"] or z["dr"]!=game["lag"]["dr"]:
                    raise ValueError("invalid or unmatched game")
                offsets=table[j*len(group)+i,2:]
                row=correct(z["steps"],z["dr"],z["changes"],z["reversals"],offsets)
                values=_summand(row)
                total.update(values)
                by_arm[arm].update(values)
                if row["post_goal"] or (name,*key,arm)==EXAMPLE:
                    details.append(dict(zip(KEYS,(name,*key,arm),strict=True),**row))
    if len(seen)!=960:
        raise ValueError("incomplete historical starts")
    return dict(finished_sha256=digest(root/"finished.json"),starts=len(seen),
                totals=dict(total),arms={arm:dict(z) for arm,z in by_arm.items()})


def audit():
    details=[]
    sources={name:_audit(name,module,verify,details) for name,module,verify in SOURCES}
    selection=ROOT/"results"/REPLICATION
    if read(selection.parent/"design.json")!=mini_plan_verify.design():
        raise ValueError("changed replication design")
    with mini_plan_verify.new_boards():
        sources[REPLICATION]=_audit(REPLICATION,mini_plan,mini_plan_score.protocol,details)
    examples=[r for r in details if tuple(r[k] for k in KEYS)==EXAMPLE]
    if len(examples)!=1 or not examples[0]["post_goal"]:
        raise ValueError("reference case not reproduced")
    return dict(schema=1,scope="first_goal_inclusive",kernel_sha256=KERNEL,
                delivery_sha256=DELIVERY,example=examples[0],archives=sources),details


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--save",type=Path,help="new summary JSON")
    p.add_argument("--affected",type=Path,help="new CSV containing only affected records")
    args=p.parse_args()
    dest=[path.resolve() for path in (args.save,args.affected) if path]
    if len(set(dest))!=len(dest) or any(path.exists() or not path.parent.is_dir() for path in dest):
        p.error("provide distinct, unused output paths with existing parent directories")
    report,details=audit()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write("\n")
    if args.affected:
        with args.affected.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(details[0]))
            w.writeheader()
            w.writerows(details)
    print("example",report["example"])
    for name,record in report["archives"].items():
        print(name,record["totals"])
        if name.startswith(("mini_routes","mini_replication")):
            for arm in ("lag","push"):
                print(arm,record["arms"][arm])


if __name__=="__main__":
    main()
