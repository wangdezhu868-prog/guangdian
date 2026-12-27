"""Require disagreement of a majority of usable unique labels before leaving contact memory."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from hardware_v3.stop.log import check
from . import contact_view as cv, push_memory as pm, push_follow as pf
from .contact_view_scene import PROBES, CHECK

ROOT = pm.ROOT.parent/"push_trials"


def unique(items):
    seen = {}
    for p in items:
        label = (p["team"],p["kind"])
        if "unknown" not in label:
            seen[label] = p if label not in seen else None
    return {k:v for k,v in seen.items() if v is not None}


def evidence(hits, prior):
    """Use only classes with a single instance in both lists. Spatial matching is not identity."""
    a,b = unique(hits), unique(prior)
    keys = sorted(a.keys() & b.keys())
    diff = pm.points([a[k] for k in keys])-pm.points([b[k] for k in keys])
    return len(keys), int(np.count_nonzero(np.linalg.norm(diff,axis=1) > pm.RADIUS))


def play(stream):
    model = pm.PushMemory()
    follow = pf.Follow(physical=False)
    lost = False
    for row in stream:
        full, _ = model.update(row)
        visible = follow.update(row)["two_frame"]
        n,bad = evidence(row["pieces"],pm.pack(model.prior_mm,model.labels))
        lost = lost or (bad >= 2 and bad*2 > n)
        yield dict(ms=row["decision"],n=n,bad=bad,fallback=lost,
                   positions=dict(full=full, two_frame=visible, consensus=visible if lost else full))


def assess(raw, case, pixels=False):
    d = json.loads(raw)
    check(d.get("layout","center") == case and d["ticks"]==18, "wrong case")
    rec = d["record"]
    stream = pm.inputs(d["packets"],rec["moving_samples"],[r["tick_ns"] for r in rec["rows"][:-1]])
    frames = list(play(stream))
    audit = cv.audit(d,verify_pixels=pixels)
    check(len(audit["rows"]) == len(frames), "partial replay")
    return dict(input_sha256=sha256(raw).hexdigest(), weights=d["weights"],
                initial=len(d["packets"][0]["pieces"]), contact_ms=audit["first_plate_ms"],
                fallback_ms=next((r["ms"] for r in frames if r["fallback"]),None),
                evidence=[[r["ms"],r["n"],r["bad"]] for r in frames],
                scores=pf.value_scores(d,frames))


def run(dest, generate=False, pixels=False):
    rows = {}
    if generate:
        check(not dest.exists(), "output exists")
    with cv.closed_loop.models() if generate else nullcontext() as weights:
        for name in (*pf.CASES,*PROBES,*CHECK):
            source = pf.CASES.get(name,(ROOT/"probes" if name in PROBES else dest)/(name+".json"))
            if generate and name in CHECK:
                cv.write(source,cv.generate(weights,layout=name),compact=True)
            a = rows[name] = assess(source.read_bytes(),name,pixels or (generate and name in CHECK))
            check(a["weights"] == rows["center"]["weights"], "different detectors")
            print(name,a["initial"],a["contact_ms"],a["fallback_ms"],
                  {k:(r["n"],r["hits"],r["value"],r["opposite"]) for k,r in a["scores"].items()},flush=True)
    total = {}
    for method in rows["center"]["scores"]:
        items = [rows[s]["scores"][method] for s in CHECK]
        total[method] = {k:sum(t[k] for t in items) for k in items[0]}
    result = dict(source="synthetic",sent_frames=0,cases=rows,check=total)
    if generate:
        cv.write(dest/"audit.json",result)
    check(result==json.loads((dest/"audit.json").read_bytes()), "changed summary")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--generate",action="store_true")
    cli.add_argument("--verify-pixels",action="store_true")
    args = cli.parse_args()
    print(run(args.dest,args.generate,args.verify_pixels)["check"])
