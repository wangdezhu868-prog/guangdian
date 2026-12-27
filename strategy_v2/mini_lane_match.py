"""Resolve regulation draws using shared fresh boards. Count undecided weigh-ins separately."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from strategy_v2 import mini_lane as p, mini_lane_score as reg, mini_lane_gold as extra
from strategy_v2.mini_lane_score import check, read, digest


def validate(row):
    check(row["valid"]==int(row["health"]==0) and row["health"]>=0 and row["winner"] in (-1,0,1),
          "invalid golden status")
    if not row["valid"]:
        return
    n=row["steps"]
    check(0<n<=12000 and 0<=row["press"]<=n and 0<=row["turns"]<=n
          and row["alerts"]>=0,"invalid golden counters")
    if row["seconds"]==0:
        check(n==12000 and row["winner"]==-1,"unresolved before 60 s")
    else:
        check(abs(row["seconds"]-n*.005)<=.00006,"inconsistent event time")


def load(root):
    folder=root/"gold"
    m=read(folder/"finished.json")
    check(dict(m,files={})==read(folder/"protocol.json") and m["sha256"]==extra.inputs()
          and m["jobs"]==list(map(list,extra.jobs())) and tuple(m["offsets"])==extra.OFFSETS
          and tuple(m["arms"])==extra.ARMS and m["mode"]==3 and m["boards"]==extra.SIZE
          and m["seconds"]==60 and m["dr_seed"]==384737 and
          m["regulation"]==digest(root/"matches/finished.json") and
          m["engine"]==read(root/"matches/finished.json")["engine"],"different golden protocol")
    check(set(m["files"])=={f"{d}_{s}.csv" for d,s in extra.jobs()},"incomplete schedule")
    out={}
    for domain,s in extra.jobs():
        path=folder/f"{domain}_{s}.csv"
        check(m["files"][path.name]==digest(path)==read(path.with_suffix(".json"))["sha256"],
              "corrupt tiebreak batch")
        with path.open(encoding="utf8",newline="") as f:
            rows=[dict(reg.parse({k:v for k,v in row.items() if k!="seconds"}),seconds=float(row["seconds"]))
                  for row in csv.DictReader(f)]
        extra.same(rows)
        off=s-p.START[domain]
        for (seed,role,side),r in zip(p.keys(s,extra.SIZE),rows[:len(rows)//2],strict=True):
            validate(r)
            check((r["domain"],r["seed"],r["role"],r["side"])==(domain,seed,role,side),
                  "misaligned rerack")
            out.setdefault((domain,seed-off,role,side),{})[off]=r
    return out


def resolve(r,gold):
    used=r["winner"]==-1
    win=reg.won(gold if used else r)
    draw=int(used and gold["winner"]<0)
    alert=int(bool(reg.alert(r) or (used and gold["alerts"])))
    return dict(win=win,loss=1-win-draw,weigh=draw,gold=int(used),gold_win=int(used)*win,
                flagged=alert,unflagged_win=win*(1-alert))


def paired(keys,x,y):
    def difference(k):
        return np.array([[a[k]-b[k] for a,b in zip(z,w,strict=True)]
                        for z,w in zip(x,y,strict=True)])
    d=difference("win")
    def split(index):
        return {str(v):np.round(d[[k[index]==v for k in keys]].sum(0),4).tolist()
                for v in sorted({k[index] for k in keys})}
    return dict(added=(d>0).sum(0).tolist(),lost=(d<0).sum(0).tolist(),net=d.sum(0).tolist(),
                win_pp=reg.sample(keys,100*d.mean(1)),by_domain=split(0),by_rival=split(2),by_side=split(3),
                unflagged_pp=reg.sample(keys,100*difference("unflagged_win").mean(1)),
                weigh_delta=difference("weigh").sum(0).tolist())


def combine(pairs,draws):
    check(pairs.keys()==draws.keys() and all(tuple(z)==extra.OFFSETS for z in draws.values()),
          "unpaired tiebreak")
    valid=[k for k,g in pairs.items() if all(r["valid"] for r in g.values())]
    needs={k for k in valid if any(r["winner"]==-1 for r in pairs[k].values())}
    keys=[k for k in valid if k not in needs or all(v["valid"] for v in draws[k].values())]
    check(keys,"no valid starts")
    data={arm:[[resolve(pairs[k][arm],draws[k][offset]) for offset in extra.OFFSETS]
               for k in keys] for arm in p.ARMS[:-1]}
    totals={arm:{v:[sum(z[j][v] for z in rows) for j in range(len(extra.OFFSETS))]
             for v in rows[0][0]} for arm,rows in data.items()}
    comparisons={a+"-whole":paired(keys,z,data["whole"]) for a,z in data.items() if a!="whole"}
    comparisons["own-signed"]=paired(keys,data["own"],data["signed"])
    return dict(starts=len(pairs),healthy_regulation=len(valid),any_draw=len(needs),common=len(keys),
                excluded=[list(k) for k in pairs if k not in keys],boards=len({k[:2] for k in keys}),
                rerack_health=dict(Counter(str(r["health"]) for z in draws.values() for r in z.values())),
                offsets=list(extra.OFFSETS),totals=totals,compare=comparisons)


def report(root):
    return combine(reg.load(root/"matches"),load(root))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,nargs="?",default=reg.DEST.parent)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=report(args.root)
    file=args.root/"match.json"
    if args.save:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    check(read(file)==result,"tiebreak result changed")
    print("paired",result["common"],"starts,",result["any_draw"],"with at least one tie")
    for k,v in result["totals"].items():
        print(k,v)
    print(result["compare"]["own-whole"])
