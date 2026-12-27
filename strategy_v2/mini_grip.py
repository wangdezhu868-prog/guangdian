"""Same 960 match starts as mini_pulse/base. Two controls duplicated, 14 distinct arms."""
import csv
from pathlib import Path
import numpy as np

from strategy_v2 import mini_pulse as p

ORIGIN=p.ROOT/"results/mini_pulse/base"
MODES=("nominal","brake_F","brake_B","brake_L","brake_R","brake_all","drive_all")
ARMS=("lag","late","zero","zero_copy")+tuple(m+s for m in MODES[1:] for s in ("","_zero"))
DESIGN=((0,0),(0,0),(0,1),(0,1))+tuple((i,z) for i in range(1,7) for z in (0,1))
TIMING=dict.fromkeys(ARMS,(3,0,0))
DIRECTIONS=("clip_F","clip_B","clip_L","clip_R")
PRIMARY="brake_all"
SIZE=60


def batches():
    for domain,seed,rows in p.batches():
        for part in (0,1):
            yield domain,seed,part,rows[part*SIZE:(part+1)*SIZE]


def name(d,b,i):
    return f"{d}_{b}_{i}.csv"


def schedule(domain,seed,group):
    keys=[s for s,_,_ in group]
    if (len(group)!=SIZE or any(not seed<=k<seed+15 for k in keys) or
            len(set(group))!=len(group)):
        raise ValueError("invalid group")
    codes=np.stack([p.profile(s,p.slot(s-p.SEEDS[domain]),domain,"lag") for s in range(seed,seed+15)])
    # Compare reset versus stock request on the SAME physical surface.
    refs=np.asarray([[s-seed,z,(k-z if mode else 0)*SIZE+j]
                     for k,(mode,z) in enumerate(DESIGN) for j,s in enumerate(keys)],np.int32)
    # Compare physical forces to the nominal grip with the SAME actuator type.
    config=np.asarray([[seat,mode,2*z*SIZE+j]
                       for mode,z in DESIGN for j,(_,_,seat) in enumerate(group)],np.int32)
    return codes,refs,config


def original(d,b):
    src=ORIGIN/f"{d}_{b}.csv"
    if p.digest(src)!=p.read(ORIGIN/"finished.json")["files"][src.name]:
        raise ValueError("damaged baseline")
    with src.open(encoding="utf8",newline="") as f:
        return {(int(r["seed"]),r["role"],int(r["side"]),r["arm"]):r for r in csv.DictReader(f)
                if r["arm"] in ("lag","zero")}


def verify(rows,domain,seed,group):
    if len(rows)!=SIZE*len(ARMS):
        raise ValueError("wrong size")
    before=original(domain,seed)
    if len(before)!=240:
        raise ValueError("incomplete reference")
    cols=set(next(iter(before.values())))
    for index,row in enumerate(rows):
        k,j=divmod(index,SIZE)
        mode,z=DESIGN[k]
        if (row["domain"]!=domain or row["arm"]!=ARMS[k] or
                (int(row["seed"]),row["role"],int(row["side"]))!=group[j] or
                int(row["health"]) or int(row["valid"])!=1 or
                set(row)!=cols|{"first_clip",*DIRECTIONS}):
            raise ValueError("wrong order, health or columns")
        first=int(row["first_clip"])
        clips=[int(row[key]) for key in DIRECTIONS]
        steps=int(row["steps"])
        if (not 0<steps<=p.NSTEP or not -1<=first<steps or
                (first>=0)!=bool(sum(clips)) or min(clips)<0 or max(clips)>steps or
                mode<=4 and any(c and i!=mode for i,c in enumerate(clips,1)) or
                any(int(row[x])!=0 for x in ("inhibited","cut_nonzero"))):
            raise ValueError("invalid force counters")
        if not mode:
            ref=before[(*group[j],"zero" if z else "lag")]
            diff={key:(ref[key],str(row[key])) for key in cols if key!="arm" and ref[key]!=str(row[key])}
            if diff:
                raise ValueError(f"changed control {index} {diff}")
        else:
            control=rows[2*z*SIZE+j]
            if int(control["dr"])!=int(row["dr"]):
                raise ValueError("unmatched delay")
            if first<0:
                untouched=cols-{"arm","raw_diff","target_diff","drive_diff"}
                if any(row[x]!=control[x] for x in untouched):
                    raise ValueError("trajectory changed without clipping")
            elif first>=int(control["steps"]):
                raise ValueError("clip after reference goal")
