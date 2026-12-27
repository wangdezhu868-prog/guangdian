"""Recount wheel-limited gold with replacement over complete board clusters, no GPU."""
from argparse import ArgumentParser
from hashlib import sha256
import csv
import json
from pathlib import Path

import numpy as np

from strategy_v2.mini_league_eval import ARMS,ROLES,CASES,DOMAINS,BATCH,inputs,schedule


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def checked(path,case,domain,start):
    expected={(s,r,side,arm) for s,r,side in inputs(start) for arm in ARMS}
    grouped={}
    with path.open(encoding="utf8",newline="") as f:
        for raw in csv.DictReader(f):
            name=raw.pop("arm")
            s,r,side=int(raw.pop("seed")),raw.pop("role"),int(raw.pop("side"))
            if (raw.pop("case")!=case or raw.pop("domain")!=domain or (s,r,side,name) not in expected):
                raise ValueError("duplicate or unexpected trial")
            expected.remove((s,r,side,name))
            time=float(raw.pop("seconds"))
            z={k:int(v) for k,v in raw.items()}
            if (z["valid"]!=int(z["health"]==0) or z["winner"] not in (-1,0,1) or
                    (not z["valid"] and z["winner"]!=-1) or z["same"]!=1 or z["alerts"]<0 or
                    z["switches"]<0 or not np.isfinite(time) or not 0<=z["opening"]<12):
                raise ValueError("health, replica or outcome")
            for who in ("first","opp"):
                t,sk=z[who+"_tick"],z[who+"_skill"]
                if not ((t==sk==-1) or (0<=t<400 and 0<=sk<12)):
                    raise ValueError("invalid push phase")
            grouped.setdefault((domain,s,r,side),{})[name]=dict(z,seconds=time,won=int(z["winner"]==side))
    if expected or any(rec["league"]!=rec["repeat"] for rec in grouped.values()):
        raise ValueError("missing result or different replica")
    return grouped


def delta(rows,a,b):
    flips=[row[a]["won"]-row[b]["won"] for row in rows]
    if not flips:
        return None
    return dict(added=flips.count(1),lost=flips.count(-1),delta_pp=round(100*sum(flips)/len(flips),3))


def numbers(rows):
    result={"n":len(rows)}
    for arm in ARMS[:-1]:
        z=[r[arm] for r in rows]
        t=[v["first_tick"]*150 for v in z if v["first_tick"]>=0]
        result[arm]=dict(wins=sum(v["won"] for v in z),draws=sum(v["winner"]<0 for v in z),
                         alerts=sum(v["alerts"]>0 for v in z),
                         entered=len(t),median_push_ms=float(np.median(t)) if t else None)
    return result


def race(z):
    # Pre-defined using old only. Never regroup by what happened in a treatment arm.
    x,y=z["first_tick"],z["opp_tick"]
    if x==y:
        return "same_or_none"
    return "rival_first" if y>=0 and (x<0 or y<x) else "our_first"


def analysis(data):
    keys=sorted(k for k,row in data.items() if all(v["valid"] for v in row.values()))
    rows=[data[k] for k in keys]
    if not rows:
        raise ValueError("no joint trials")
    result=dict(starts=len(data),joint=numbers(rows),invalid=len(data)-len(rows))
    for name,labels,func in (("role",ROLES,lambda k:k[2]),("domain",DOMAINS,lambda k:k[0]),
            ("opening_order",("rival_first","our_first","same_or_none"),lambda k:race(data[k]["old"]))):
        result[name]={role:numbers([data[k] for k in keys if func(k)==role]) for role in labels}
    result["untrained_roles"]=numbers([data[k] for k in keys if k[2] in ("br2","br3")])
    result["opening_changed"]=sum(row["old"]["opening"]!=row["league"]["opening"] for row in rows)
    result["push_skill_changed"]=sum(row["old"]["first_skill"]!=row["league"]["first_skill"] for row in rows)
    result["opening_skills"]={arm:{str(i):sum(r[arm]["opening"]==i for r in rows) for i in range(12)}
                               for arm in ARMS[:-1]}
    for a,b in (("league","old"),("old_project","old"),("league_project","league")):
        rng=np.random.default_rng(530951)
        draws=np.zeros((16384,2),dtype=np.int32)
        for d in DOMAINS:
            boards=sorted({k[1] for k in data if k[0]==d})
            array=np.zeros((len(boards),2),np.int32)
            for k in keys:
                if d==k[0]:
                    array[boards.index(k[1])]+=[data[k][a]["won"]-data[k][b]["won"],1]
            sample=rng.integers(0,len(boards),(len(draws),len(boards)))
            draws+=array[sample].sum(axis=1,dtype=np.int32)
        if (draws[:,1]==0).any():
            raise ValueError("empty resampled group")
        interval=np.quantile(100*draws[:,0]/draws[:,1],[.025,.975])
        result[a+"_vs_"+b]=dict(**delta(rows,a,b),interval95_pp=interval.round(3).tolist())
    return result


def summarize(dest):
    completed=read(dest/"finished.json")
    lock=dest/"protocol.json"
    spec=read(lock)
    attrs=dict(arms=ARMS,roles=ROLES,cases=CASES,domains=DOMAINS,batch=BATCH)
    if (any(spec[k]!=v for k,v in json.loads(json.dumps(attrs)).items()) or
        digest(lock)!=completed["protocol"]):
        raise ValueError("experiment mismatch")
    files={}
    result=dict(manifest=digest(dest/"finished.json"))
    for case in CASES:
        data={}
        for domain,start in schedule(case):
            path=dest/f"{case}_{domain}_{start}.csv"
            files[path.name]=digest(path)
            data.update(checked(path,case,domain,start))
        result[case]=analysis(data)
    if files!=completed["files"]:
        raise ValueError("trial files changed")
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    totals=summarize(args.dest)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(totals,f,indent=2,allow_nan=False)
            f.write("\n")
    for case in CASES:
        print(case,totals[case]["joint"],totals[case]["league_vs_old"])
        print("rival_first",totals[case]["opening_order"]["rival_first"])
