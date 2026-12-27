"""Does the incoming puck first appear too late in the fixture?

Extend the trajectory in MuJoCo, preserving the old arrival state and
deadline. Run both X filters on identical images. For the moving distractor
the insert clock also moves, so only solo isolates the approach length.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from . import return_entry as entry, return_screen as screen

b = screen.b
check = b.check
OUT = b.OUT.with_name("return_window.json")
POLICIES = tuple(("visible",s) for s in ("rear","track","hybrid"))
NAMES = ("hold",)+tuple(p+"visible_"+s for p in ("","long_") for _,s in POLICIES)
# 610 mm was selected in a preceding sensitivity screen. No held-out claim.
GRID = [(640,"release",layout,l) for l in entry.EARLY for layout in ("solo","decoy")]
GRID += [(610,arm,"solo",0) for arm in b.field.m.FACES]


def visibility(rows):
    def count(rs):
        n = 0
        for r in rs:
            t = r["visible"]["visible"]["first"]
            stop = r["paths"]["hold"]["first_ms"] or r["due"]
            n += int(t is not None and t<min(stop,r["due"]))
        return [n,len(rs)]
    return {k:count([r for r in rows if r["lane"].startswith(k)]) for k in ("in","out")}


def compare(r,z,early,station):
    check(z["spawn"]+early==r["spawn"] and z["resume"]==r["resume"] and
          z["due"]==r["due"],"changed arrival or permission clock")
    if station==640 and r["layout"]=="solo":
        # The passive car and the free lane should have the same interaction.
        a,c = r["paths"]["hold"],z["paths"]["hold"]
        check(all(a[k]==c[k] for k in ("strict","back","own","incoming","first_ms")),
              "passive counterfactual changed")
    if station==640 and early==0:
        for name in NAMES:
            old = name.removeprefix("long_")
            vote = r["votes"][old]
            check(z["votes"][name]==vote and z["paths"][vote["path"]]==r["paths"][vote["path"]],
                  "disagreement with original camera fixture")


def study():
    inputs,_ = b.sources()
    raw = b.OUT.read_bytes()
    parent = json.loads(raw)
    check(parent["parent_sha256"]==sha256(b.stock.OUT.read_bytes()).hexdigest()
          and parent["mujoco"]==b.field.sim.mj.__version__,"different parent")
    model,rig = b.field.sim.field(),b.return_view.ReturnView()
    checks = [entry.verify(model,c,l) for c in inputs.values() for l in entry.EARLY]
    data,summary,rollouts = {},{},0
    t = monotonic()
    for station,arm,layout,lead in GRID:
        label = f"{station}_{arm}_{layout}_{lead}"
        reference = [r for r in parent["rows"] if r["layout"]==layout and r["arm"]==arm]
        check(len(reference)==96 and station in b.field.sw.probe.st.STATIONS,"incomplete design")
        rows = []
        with patch.object(b.field.sw,"TARGET",station):
            for r in reference:
                origin = inputs[screen.key(r)]
                ctrl = entry.entry(origin,lead)
                check(b.clutter(layout,ctrl)==b.clutter(layout,origin),"different initial decoy")
                z = b.simulate(model,rig,ctrl,arm,r["due"],layout,policies=POLICIES,extended=POLICIES)
                compare(r,z,lead,station)
                rows.append(z)
                rollouts += len(z["paths"])
        check(b.field.sw.TARGET==640,"station override leak")
        data[label] = rows
        summary[label] = dict(sight=visibility(rows),scores=b.summarize(rows,NAMES))
        print(label,round(monotonic()-t,2),rollouts,summary[label]["sight"],
              [s["both"] for s in summary[label]["scores"].values()],flush=True)
    return dict(source=sha256(raw).hexdigest(),scope="Simulation, no hardware or new test split",
                free=checks,physical_rollouts=rollouts,summary=summary,rows=data)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    b.audit(study(),args.out,args.save)
