"""Is the early return cue lost at capture, in transit or on the ground?

Secondary screen. Change a single condition around the stock camera/drive
fixture. No tuning per launch, no correction of a missed observation.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from . import return_blind as b

check = b.check
OUT = b.OUT.with_name("return_screen.json")
# Deliberately do not optimise with the scoring labels. Only report invariants.
METHODS = ("hold","visible_rear","visible_track","visible_hybrid","all_rear")
VARIANTS = {
    "nominal":{}, "station610":dict(station=610),"station680":dict(station=680),
    "lag25":dict(lag=25),"interval150":dict(interval=150),
    "shift5":dict(noise=5),"shift_minus5":dict(noise=-5),"phase10":dict(phase=10),
    "brake_all":dict(grip="brake_all"),"lower":dict(grip="lower"),
    **{f"brake_{k}":dict(grip="brake_"+k) for k in "FBLR"}
}


def key(r):
    return (r["case"],r["lane"],r["start"],r["stop"])


def scenario(r):
    # Keep all three floor conditions and both directions of each lane.
    # Mirror the perturbation signs; the full-grid result stays separate.
    return (r["start"],r["stop"]) in ((-1,1),(1,-1)) and r["layout"]=="solo"


def prepare():
    inputs,_ = b.sources()
    raw = b.OUT.read_bytes()
    parent = json.loads(raw)
    check(parent["parent_sha256"]==sha256(b.stock.OUT.read_bytes()).hexdigest()
          and parent["mujoco"]==b.field.sim.mj.__version__,"different parent")
    rows = [r for r in parent["rows"] if scenario(r)]
    check(len(rows)==96 and all(r["phase"]==5 and r["grip"] is None for r in rows),
          "incomplete sensitivity sample")
    return sha256(raw).hexdigest(),rows,inputs


def compact(row):
    baseline = row["paths"]["hold"]
    cutoff = min(baseline["first_ms"] or row["due"],row["due"])
    facts = {}
    for name in METHODS:
        vote = row["votes"][name]
        z = row["paths"][vote["path"]]
        facts[name] = dict(strict=z["strict"],back=z["back"],both=z["strict"] and z["back"],
            own=z["own"]=="rested_in",pending=z["unresolved"],source=vote["source"],
            ms=vote.get("command"),early=vote["source"]=="incoming" and vote["command"]<cutoff)
    return dict(**{k:row[k] for k in ("case","lane","start","stop","due","arm","spawn","resume")},
                cutoff=cutoff,sight=row["visible"]["visible"]["first"],facts=facts)


def replay(model,rig,control,row,variant):
    params = VARIANTS[variant].copy()
    station = params.pop("station",640)
    check(station in b.field.sw.probe.st.STATIONS,"unregistered station")
    # The same global constant is read by the waypoint and station scoring.
    with patch.object(b.field.sw,"TARGET",station):
        z = b.simulate(model,rig,control,row["arm"],row["due"],"solo",**params)
    check(b.field.sw.TARGET==640,"station override leak")
    return compact(z),len(z["paths"])


def report(rows):
    table = {}
    for arm in b.field.m.FACES:
        group = [r for r in rows if r["arm"]==arm]
        scores = {}
        for k in METHODS:
            pairs = [(r["facts"]["hold"],r["facts"][k]) for r in group]
            scores[k] = {f:sum(z[f] for _,z in pairs) for f in ("strict","back","both","early","own","pending")}
            scores[k].update(gained=sum(not a["strict"] and z["strict"] for a,z in pairs),
                             lost=sum(a["strict"] and not z["strict"] for a,z in pairs))
        table[arm] = dict(n=len(group),scores=scores,
            in_time=sum(r["sight"] is not None and r["sight"]<r["cutoff"] for r in group))
    return table


def study():
    parent,rows,inputs = prepare()
    model,rig = b.field.sim.field(),b.return_view.ReturnView()
    table,summary,rollouts = {},{},0
    t = monotonic()
    for variant in VARIANTS:
        data = []
        for r in rows:
            if variant=="nominal":
                data.append(compact(r))
                continue
            record,n = replay(model,rig,inputs[key(r)],r,variant)
            rollouts += n
            data.append(record)
        table[variant] = data
        summary[variant] = report(data)
        print(variant,round(monotonic()-t,2),rollouts,
              [[s["scores"][k]["both"] for k in METHODS] for s in summary[variant].values()],flush=True)
    return dict(source=parent,scope="Paired sensitivity only. No device.",variants=VARIANTS,
                physical_rollouts=rollouts,summary=summary,rows=table)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    b.audit(study(),args.out,args.save)
