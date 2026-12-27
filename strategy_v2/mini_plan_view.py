"""Open a route audit locally. Only draw geometry present in the baseline CSV."""
import csv
import json
from argparse import ArgumentParser
from pathlib import Path
from strategy_v2 import mini_plan as c, mini_plan_score as audit


def samples(root):
    meta=audit.protocol(root)
    data=[]
    for d,b,layout in c.batches():
        def key(row):
            return int(row["seed"]),row["role"],int(row["side"])
        games=audit.load_batch(audit.verify_file(root,meta,f"{d}_{b}.csv"),d,layout,c.ARMS)
        by_key=dict(zip(layout,games,strict=True))
        seen=set()
        with audit.verify_file(root,meta,f"{d}_{b}_events.csv").open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                k=key(row)
                g=by_key[k]
                if k in seen or not all(v["valid"] for v in g.values()):
                    continue
                event=audit.classify(row,g["lag"])
                if not event["blocked"]:
                    continue
                seen.add(k)
                def point(stem):
                    return [float(row[stem+j]) for j in "xy"]
                data.append(dict(domain=d,seed=k[0],role=k[1],seat=k[2],tick=event["t"],
                    clock=event["clock"],stage=event["stage"],reason=event["reason"],
                    alone=event["alone"],slot=int(float(row["lost"])),opp=point("o"),
                    route=[point(s) for s in ("","a","b","s","e")],eta=float(row["eta"]),
                    outcomes=[[v["winner"],v["wire"],v["alerts"]] for v in g.values()]))
    if len(data)!=c.read(root/"score.json")["planning"]["games"]["blocked"]:
        raise ValueError("sample count")
    return data


def page(root):
    body=(c.ROOT/"mini_plan_view.html").read_text(encoding="utf8")
    return body.replace("/*events*/[]",json.dumps(samples(root),separators=(",",":"),allow_nan=False)
                        .replace("<","\\u003c"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    html=page(args.root)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        f.write(html)
