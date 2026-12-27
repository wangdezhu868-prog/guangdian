"""Build the local two-lane crossing replay from the verified simulation archive."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from hardware_v3.stop.log import check
from . import cross_drive as sim

ROOT=Path(__file__).resolve().parent/"results/cross_drive"


def timeline(record):
    out=[]
    fix=None
    for i,item in enumerate(record["moving_samples"]):
        row=record["rows"][i]
        event=item["motion"]
        if row["policy_execution"] and row["policy_use"]["fix"]:
            fix=row["observation"]["fix"]["xy"]
        ex=row["policy_execution"]
        points=ex["route_input"]["remaining_mm"] if ex else []
        meta=event["guard"]
        out.append(dict(ms=i*150,own=event["odom_mm"],fix=fix,age=meta["age_ms"],
                        aim=points[0] if points else None,action=meta["action"],
                        stop=meta["margin_mm"],v=[round(1000*event["applied"][k]) for k in ("vx_m_s","vy_m_s")]))
    dt=len(event["sampled_body"])*10
    out.append(dict(ms=i*150+dt,own=event["end_mm"],fix=fix,age=None if fix is None else meta["age_ms"]+dt,
                    aim=None,action="end",stop=None,v=None))
    for e in out:
        e["opp"]=sim.c.path(record["rival"],sim.DX,e["ms"]/1000)
        e["gap"]=max(abs(a-b) for a,b in zip(e["opp"],e["own"]))-328
    return out


def page(root=ROOT):
    folder=root/"matches"
    summary=json.loads((folder/"summary.json").read_bytes())
    payload={}
    for name,result in summary["table"].items():
        raw=(folder/(name+".json")).read_bytes()
        check(sha256(raw).hexdigest()==result["sha256"],"trace changed")
        d=json.loads(raw)
        check(name=="_".join((d["release"],d["rival"],d["arm"])),"wrong branch")
        payload[name]=timeline(d)
        for t,xy in result["offset_mm"].items():
            p=next(q["own"] for q in payload[name] if q["ms"]==int(t))
            check([round(x-y,3) for x,y in zip(p,sim.c.OWN)]==xy,"different motion")
    check(len(payload)==len(sim.RELEASE)*8,"incomplete crossing experiment")
    source=Path(__file__).with_name("cross_view.html").read_text(encoding="utf8")
    return source.replace("/*payload*/",json.dumps(payload,separators=(",",":"),allow_nan=False).replace("<",r"\u003c"))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    html=page()
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            f.write(html)
    else:
        check(html==(ROOT/"replay.html").read_text(encoding="utf8"),"different replay")
