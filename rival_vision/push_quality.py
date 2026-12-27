"""Compare signed field values against the active policy slots. Never change the policy."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np
from hardware_v3.stop.log import check
from . import contact_view as cv, push_memory as pm, push_follow as pf, push_consensus as pc
from .contact_view_scene import CHECK


def original(row):
    items = []
    for x,y,team,value,age,conf,*_ in row["policy_execution"]["plan"]["tracks"]:
        if age < 0 or conf < .14:
            continue
        valid = team in (0,1) and value in pf.VALUES.values()
        signed = int(value)*(1 if team == 0 else -1) if valid else None
        items.append((x,y,signed))
    return items


def judge(items, state, labels):
    # Number the coordinates only for the scoring join. No fictitious species.
    probe = [dict(x=x,y=y,team="slot",kind=str(i)) for i,(x,y,_) in enumerate(items)]
    matched, extra = cv.centers(probe,state)
    counts = dict(n=len(labels),hits=0,extra=extra,value=0,opposite=0,unknown=0)
    for det,label in zip(matched,labels,strict=True):
        if det["error"] is None:
            continue
        counts["hits"] += 1
        s = items[int(det["pred"].split("_")[1])][2]
        v = pf.signed(label)
        if s is None:
            counts["unknown"] += 1
        else:
            counts["opposite"] += int(s*v<0)
            counts["value"] += int(s==v)
    return counts


def report(rounds=0):
    frozen = json.loads((pc.ROOT/"check"/"audit.json").read_bytes())
    packets, results = {}, {}
    for name in CHECK:
        raw = (pc.ROOT/"check"/(name+".json")).read_bytes()
        case = frozen["cases"][name]
        check(sha256(raw).hexdigest()==case["input_sha256"], "changed replay")
        d = json.loads(raw)
        rec, ref = d["record"], d["reference"]
        stream = packets[name] = list(pm.inputs(d["packets"],rec["moving_samples"],
                                     [r["tick_ns"] for r in rec["rows"][:-1]]))
        frames = list(pc.play(stream))
        result = results[name] = {}
        for i,frame in enumerate(frames):
            if stream[i]["ms"] <= case["contact_ms"]:
                continue
            target = ref["snapshots"][2*i+1]
            check(target["ms"] == frame["ms"], "unpaired decision")
            rows = {"stock":original(rec["rows"][i+1])}
            for key,items in frame["positions"].items():
                rows[key] = [(h["x"],h["y"],pf.signed(h["team"]+"_"+h["kind"])) for h in items]
            for method, items in rows.items():
                score = judge(items,target,ref["labels"])
                acc = result.setdefault(method,dict.fromkeys(score,0))
                for k,v in score.items():
                    acc[k] += v
        for mode, stats in case["scores"].items():
            check(all(stats[k] == v for k,v in result[mode].items()), "signed recount")
    total = {}
    for mode, item in results[CHECK[0]].items():
        total[mode] = {k:sum(r[mode][k] for r in results.values()) for k in item}
    if rounds:
        samples = []
        for _ in range(rounds):
            for stream in packets.values():
                it = pc.play(stream)
                for i in range(len(stream)):
                    start = perf_counter_ns()
                    next(it)
                    samples.append((i==0,(perf_counter_ns()-start)*1e-6))
        for initial in (True,False):
            v = [t for first,t in samples if first == initial]
            print("setup" if initial else "update",len(v),"p50 p95 max ms",np.percentile(v,[50,95,100]))
    return dict(source="synthetic",sent_frames=0,cases=results,total=total)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rounds", type=int, choices=range(21),default=0)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    path = pc.ROOT/"quality.json"
    data = report(args.rounds)
    if args.save:
        cv.write(path,data)
    check(json.loads(path.read_bytes()) == data,"different baseline")
    print(data["total"])
