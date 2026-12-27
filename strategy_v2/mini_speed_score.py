"""Offline factorial recount, including old-policy cross-checks against the pre-existing holdout."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from strategy_v2.mini_speed import BLOCKS,DOMAINS,inputs
from strategy_v2.mini_league_score import digest,read,checked,delta


def collect(root):
    folder=root/"speed"
    holdout=root/"holdout"
    manifest=read(folder/"finished.json")
    protocol=read(folder/"protocol.json")
    original=read(holdout/"finished.json")
    if (manifest["protocol"]!=digest(folder/"protocol.json") or
        protocol["control"]!=digest(holdout/"finished.json") or
        protocol["blocks"]!=json.loads(json.dumps(BLOCKS)) or protocol["domains"]!=DOMAINS):
        raise ValueError("protocol mismatch")
    refs={"30":"low","65":"standard","both":"peer"}
    data={}
    for domain,start in DOMAINS.items():
        for name,group in BLOCKS.items():
            expected={(d,s,r,v) for d,s,r in inputs(start) for v in group}
            path=folder/f"{name}_{domain}.csv"
            if digest(path)!=manifest["files"][path.name]:
                raise ValueError("trial digest")
            with path.open(encoding="utf8",newline="") as f:
                for row in csv.DictReader(f):
                    s,r,side,v=int(row["seed"]),row["role"],int(row["side"]),row["variant"]
                    if row["domain"]!=domain or (s,r,side,v) not in expected:
                        raise ValueError("unexpected or duplicate trial")
                    expected.remove((s,r,side,v))
                    item={k:int(row[k]) for k in ("valid","health","winner","alerts","first_tick","live","limited")}
                    item.update(seconds=float(row["seconds"]),allocated=float(row["allocated_mm_s"]))
                    if (item["valid"]!=int(item["health"]==0) or item["winner"] not in (0,1,-1)
                        or not 0<=item["limited"]<=item["live"]<=20 or item["alerts"]<0
                        or not 0<=item["allocated"]<=1000*group[v][0] or not -1<=item["first_tick"]<400):
                        raise ValueError("invalid outcome")
                    item["won"]=int(item["winner"]==side)
                    data.setdefault((domain,s,r,side),{})[v]=item
            if expected:
                raise ValueError("incomplete")
        for v,case in refs.items():
            p=holdout/f"{case}_{domain}_{start}.csv"
            if digest(p)!=original["files"][p.name]:
                raise ValueError("old-policy holdout modified")
            for k,arms in checked(p,case,domain,start).items():
                if any(arms["old"][key]!=data[k][v][key] for key in
                       ("winner","valid","health","seconds","alerts","first_tick")):
                    raise ValueError(f"holdout divergence at {v} {k}")
    if any(r["65"]!=r["repeat"] for r in data.values()):
        raise ValueError("different result from repeated speed")
    return data


def summary(rows):
    if not rows:
        raise ValueError("no joint trials")
    out={}
    for k in rows[0]:
        sample=[r[k] for r in rows]
        early=[z["first_tick"]*150 for z in sample if z["first_tick"]>=0]
        out[k]=dict(wins=sum(z["won"] for z in sample),draws=sum(z["winner"]<0 for z in sample),
            alerts=sum(z["alerts"]>0 for z in sample),entering=len(early),
            median_phase_ms=float(np.median(early)) if early else None,
            early_saturation_pct=round(100*sum(z["limited"] for z in sample)/sum(z["live"] for z in sample),2),
            mean_allocated_mm_s=round(float(np.mean([z["allocated"] for z in sample])),2))
    return out


def summarize(root):
    data=collect(root)
    keys=sorted(k for k,d in data.items() if all(x["valid"] for x in d.values()))
    rows=[data[k] for k in keys]
    result=dict(starts=len(data),joint=len(keys),invalid=len(data)-len(keys),
        prior_checks=3*len(data),repeats=len(data),totals=summary(rows),contrasts={})
    for d in DOMAINS:
        result[d]=summary([data[k] for k in keys if k[0]==d])
    for a,b in (("40","30"),("50","40"),("60","50"),("65","60"),("65","30"),
                ("both","slow_pair"),("camera","65"),("both","wheels"),("wheels","65"),
                ("both","camera"),("slow_pair","30")):
        rng=np.random.default_rng(5861)
        boot=np.zeros((16384,2))
        for domain in DOMAINS:
            boards=sorted({k[1] for k in data if k[0]==domain})
            values=np.zeros((len(boards),2))
            for k in keys:
                if k[0]==domain:
                    values[boards.index(k[1])]+=[data[k][a]["won"]-data[k][b]["won"],1]
            boot+=values[rng.integers(0,len(boards),(len(boot),len(boards)))].sum(axis=1)
        if (boot[:,1]==0).any():
            raise ValueError("empty sample")
        ci=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975])
        result["contrasts"][a+"_vs_"+b]=dict(**delta(rows,a,b),interval95_pp=ci.round(3).tolist())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    totals=summarize(args.root)
    if args.out:
        with args.out.open("x",encoding="utf8") as f:
            json.dump(totals,f,indent=2,allow_nan=False)
            f.write("\n")
    for name,row in totals["totals"].items():
        print(name,row)
    print(totals["contrasts"])
