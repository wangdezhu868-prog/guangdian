"""Portable CSV-level recount of the G15 offline replay bundle. Standard library only."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import json
import csv

ROOT=Path(__file__).resolve().parent


def verify(ok,message):
    if not ok:
        raise ValueError(message)


def load(file):
    return json.loads((ROOT/file).read_text("utf8"))


def main():
    for n,expected in load("SHA256.json").items():
        verify(sha256((ROOT/n).read_bytes()).hexdigest()==expected,n)
    report=load("report.json")
    with (ROOT/"pairs.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    groups=defaultdict(list)
    keys=set()
    for r in rows:
        groups[r["board"]].append(r["included"])
        keys.add(tuple(r[k] for k in ("board","domain","variant","opponent","side")))
        cont="late" if int(r["late"]) else "ppo"
        early=int(r["proposed"])
        expected={"ppo":"ppo","repeat":"repeat","vision":"race" if early else cont,
                  "keep":"race" if early and float(r["keep_score"])>.025 else cont,
                  "extra":"race" if int(r["eligible"]) and float(r["extra_score"])>.020 else cont}
        for name,arm in expected.items():
            verify(r[name+"_arm"]==arm,"Action "+name)
            for other,branch in expected.items():
                if arm==branch:
                    for what in ("flag","seconds","outcome"):
                        verify(r[name+"_"+what]==r[other+"_"+what],"Shared action did not use same endpoint")
    verify(len(keys)==len(rows)==1920 and len(groups)==48,"Repeated key")
    verify(all(len(g)==40 and len(set(g))==1 for g in groups.values()),"Incomplete cluster")
    rows=[r for r in rows if r["included"]=="1"]
    for name,ref in (("vision","ppo"),("repeat","ppo"),("keep","ppo"),("keep","vision"),("extra","ppo"),("extra","vision")):
        key=name if ref=="ppo" else name+"_vs_vision"
        q=report["comparisons"][key]
        for tag,subset in (("all",rows),("strong",[r for r in rows if r["opponent"] in ("raid","buzzer")]),
                  *((k,[r for r in rows if k in (r["domain"],r["side"],r["variant"])]) for k in ("main","random","red","white","A","B"))):
            z=q[tag]
            v=[sum(r[k+"_outcome"]=="win" for r in subset) for k in (ref,name)]
            rsk=[sum(int(r[k+"_flag"]) for r in subset) for k in (ref,name)]
            verify(z["wins"]==v and z["risk"]==rsk and z["n"]==len(subset),"Counts "+tag)
            verify(sum(r[name+"_arm"]!=r[ref+"_arm"] for r in subset)==z["changed"],"Action differences")
            verify(abs((v[1]-v[0])*100./len(subset)-z["estimate"]["pp"])<.000051,"Difference "+tag)
    print("G12 replay fixture only" if report["fixture"] else "G15 verified",len(rows),"paired starts")


if __name__=="__main__":
    main()
