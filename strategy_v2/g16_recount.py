"""Portable G16 stability and policy count checks. Python 3 standard library alone."""
import hashlib
import json
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def load(file):
    return json.loads((ROOT/file).read_text("utf8"))


def csv_rows(file):
    with (ROOT/file).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    for name,h in load("SHA256.json").items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,"File "+name)
    stat=load("stability.json")
    reference=load("report.json")
    check(reference["protocol"]==stat["protocol"] and reference["fixture"]==stat["fixture"],"Registry")
    a,b=csv_rows("pairs.csv"),csv_rows("drift.csv")
    seen=set()
    for r,s in zip(a,b):
        k=tuple(r[z] for z in ("board","domain","mirror","side","opponent","included"))
        check(k==tuple(s[z] for z in ("board","mode","mirror","side","opponent","included")),"Mismatch")
        seen.add(k[:-1])
        for f,t in (("win","flip"),("flag","flag"),("seconds","gold_time")):
            check(int(s[t])==(float(r["ppo_"+f])!=float(r["repeat_"+f])),"PPO "+f)
        on=int(r["legal"]) and float(r["pred_lower"])>.02 and float(r["pred_risk"])<=0.
        check(r["robust_arm"]==("race" if on else "ppo"),"Policy gate")
    check(len(a)==len(b)==len(seen)==1920,"Duplicate key")
    a,b=([r for r in x if int(r["included"])] for x in (a,b))
    check(len(a)==40*stat["layouts"],"Missing cases")
    s=stat["replay"]["all"]
    for name in ("flip","flag","winner","score","gold_time","active","cmd","skills","qpos",
                 "local","tracks","pressure","contact","physical_bits","recorded_bits","settled_q"):
        check(s[name]==sum(int(r[name]) for r in b),"Stability "+name)
    for name,m in stat["verified"].items():
        q=reference["comparisons"][name]["all"]
        requests=0
        diffs=[]
        costs=[]
        w=f=0
        for row in a:
            arm=row[name+"_arm"]
            w+=int(row[arm+"_win"])
            f+=int(row[arm+"_flag"])
            if arm=="ppo":
                continue
            requests+=1
            diffs.append([int(row[arm+"_win"])-int(row[z+"_win"]) for z in ("ppo","repeat")])
            costs.append([int(row[arm+"_flag"])-int(row[z+"_flag"]) for z in ("ppo","repeat")])
        check(w==m["wins"] and f==m["flags"] and requests==q["requests"],"Totals "+name)
        check([sum(x[i] for x in diffs) for i in (0,1)]==q["net"],"Wins "+name)
        check([sum(x[i] for x in costs) for i in (0,1)]==q["risk"],"Risk "+name)
        check(sum(map(min,diffs))==m["lower"]==q["lower"]["delta"],"Lower "+name)
        check(sum(map(max,costs))==m["upper_flags"]==q["upper_risk"],"Upper "+name)
    print("G15 temporary test only" if stat["fixture"] else "G16 offline totals verified",len(a),"pairs")


if __name__=="__main__":
    main()
