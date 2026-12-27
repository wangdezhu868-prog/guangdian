"""Compare 610 and 640 mm without a visual cue on fresh incoming paths.

The screen chose the alternative. No station selection on this draw. Use
Latin hypercube offsets inside the original probe bounds and mirror them
across the centre line. Validate every empty path before using any result.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

from scipy.stats import qmc

from . import return_field as field

probe,check = field.sw.probe,field.check
OUT = Path(__file__).with_suffix(".json")
STATIONS = (640,610)
SEED = 842701
DRAWS = 4


def controls(model):
    base = probe.path
    lanes = sorted(field.d.LANES)
    check(len(lanes)==4,"different lane set")
    strata = qmc.LatinHypercube(d=2,seed=SEED).random(DRAWS*2*len(field.c.CASES))
    conditions = []
    for case in sorted(field.c.CASES):
        for direction in ("in","out"):
            mirrors = [x for x in lanes if x.startswith(direction+"_")]
            check(len(mirrors)==2,"expected two sides")
            for j in range(DRAWS):
                a,b = 2*strata[len(conditions)//2]-1

                def path(lane,sa,sb):
                    low = base(lane,-1,-1)
                    high = base(lane,1,1)
                    return tuple(float(x+(1.+u)*.5*(y-x)) for x,y,u in zip(low,high,(a,b),strict=True))

                with patch.object(probe,"path",path):
                    pair = [probe.control(model,case,lane,1 if a>=0 else -1,1 if b>=0 else -1)
                            for lane in mirrors]
                for key in ("start_y_offset_mm","stop_y_offset_mm"):
                    check(abs(pair[0][key]+pair[1][key])<1.e-6,"asymmetric test")
                for c in pair:
                    conditions.append(dict(c,draw=j,fractions=[float(a),float(b)]))
    return conditions


def trial(model,c,arm,due,phase,station):
    check(station in STATIONS and station in probe.st.STATIONS,"station")
    with patch.object(field.sw,"TARGET",station):
        z = field.run(model,c,arm,due,[],None,phase)
    check(z["decision"] is None and not z["extras"] and field.sw.TARGET==640,"changed design")
    return dict(clean=z["clean"],own=z["own"]["status"],incoming=z["incoming"]["status"],
                back=z["usable_ms"] is not None,confirmed=z["confirmed_ms"],at_due=z["ready_at_due"],
                first=z["hits_ms"]["plate"][:1],final=z["car_final_mm"])


def summarize(rows):
    result = {}
    for arm in field.m.FACES:
        for phase in field.stock.PHASES:
            pairs = [(r["640"],r["610"]) for r in rows if (r["arm"],r["phase"])==(arm,phase)]
            stats = {}
            for j,x in enumerate(STATIONS):
                subset = [p[j] for p in pairs]
                confirmed = [z["confirmed"] for z in subset if z["confirmed"] is not None]
                stats[str(x)] = dict(clean=sum(z["clean"] for z in subset),
                    both=sum(z["clean"] and z["back"] for z in subset),
                    own=sum(z["own"]=="rested_in" for z in subset),
                    goals=sum(z["incoming"]=="rested_in" for z in subset),
                    unresolved=sum("unresolved" in (z["incoming"],z["own"]) for z in subset),
                    ready=sum(z["at_due"] for z in subset),confirmed=len(confirmed),
                    median_confirmed=median(confirmed) if confirmed else None)
            result[f"{arm}_{phase}"] = dict(n=len(pairs),stations=stats,
                gained=sum(b["clean"] and not a["clean"] for a,b in pairs),
                lost=sum(a["clean"] and not b["clean"] for a,b in pairs))
    return result


def study():
    model = field.sim.field()
    cs = controls(model)
    rows = []
    for i,c in enumerate(cs):
        for arm in field.m.FACES:
            for phase in field.stock.PHASES:
                for due in probe.DUE:
                    scores = {str(x):trial(model,c,arm,due,phase,x) for x in STATIONS}
                    rows.append(dict(i=i,arm=arm,phase=phase,due=due,**scores))
    check(len(cs)==48 and len(rows)==384,"incomplete grid")
    return dict(source="unopposed control verified, synthetic MuJoCo only",seed=SEED,sent_frames=0,
                mujoco=field.sim.mj.__version__,controls=cs,rows=rows,summary=summarize(rows))


if __name__=="__main__":
    from .return_blind import audit
    cli = ArgumentParser()
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    result = study()
    audit(result,args.out,args.save)
    for name,r in result["summary"].items():
        print(name,r)
