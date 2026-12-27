"""Switch a whole push to the observation branch on an incompatible known label."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check
from . import contact_view as cv, push_memory as pm, push_follow as pf
from .contact_view_scene import PROBES


def mismatch(hits, prior):
    """Do not assume unique identities. Allow any nearby track of the same known class."""
    for h in hits:
        if "unknown" in (h["team"], h["kind"]):
            continue
        pts = [p for p in prior if (p["team"],p["kind"]) == (h["team"],h["kind"])]
        if pts and np.min(np.linalg.norm(pm.points(pts)-pm.points([h]),axis=1)) > pm.RADIUS:
            return True
    return False


def play(stream):
    model = pm.PushMemory()
    follow = pf.Follow(physical=False)
    lost = False
    for row in stream:
        full, _ = model.update(row)
        visible = follow.update(row)["two_frame"]
        lost = lost or mismatch(row["pieces"], pm.pack(model.prior_mm,model.labels))
        yield dict(ms=row["decision"],fallback=bool(lost),
                   positions=dict(full=full, two_frame=visible, guard=visible if lost else full))


def assess(raw, case, pixels):
    d = json.loads(raw)
    check(d.get("layout","center") == case and d["ticks"] == 18, "wrong layout")
    rec = d["record"]
    stream = pm.inputs(d["packets"],rec["moving_samples"],[r["tick_ns"] for r in rec["rows"][:-1]])
    frames = list(play(stream))
    audit = cv.audit(d,verify_pixels=pixels)
    check(len(audit["rows"]) == len(frames), "partial replay")
    first = next((r["ms"] for r in frames if r["fallback"]),None)
    scores = pf.value_scores(d,frames)
    return dict(input_sha256=sha256(raw).hexdigest(), weights=d["weights"], initial=len(d["packets"][0]["pieces"]),
                contact_ms=audit["first_plate_ms"], fallback_ms=first, scores=scores)


def run(root, generate=False, pixels=False):
    dest = root/"audit.json"
    if generate:
        check(not root.exists(), "existing replay folder")
    rows = {}
    with cv.closed_loop.models() if generate else nullcontext() as weights:
        for name in (*pf.CASES,*PROBES):
            source = pf.CASES.get(name, root/(name+".json"))
            if generate and name in PROBES:
                cv.write(source, cv.generate(weights,layout=name),compact=True)
            a = rows[name] = assess(source.read_bytes(),name,pixels or (generate and name in PROBES))
            check(a["weights"] == rows["center"]["weights"], "different detectors")
            print(name, a["initial"], a["contact_ms"], a["fallback_ms"],
                  {k:(r["n"],r["hits"],r["value"],r["opposite"]) for k,r in a["scores"].items()},flush=True)
    total = {}
    for method in rows["center"]["scores"]:
        items = [rows[s]["scores"][method] for s in PROBES]
        total[method] = {k:sum(t[k] for t in items) for k in items[0]}
    result = dict(source="synthetic",sent_frames=0,cases=rows,probes=total)
    if generate:
        cv.write(dest,result)
    check(result == json.loads(dest.read_bytes()), "recount changed")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--generate", action="store_true")
    cli.add_argument("--verify-pixels", action="store_true")
    args = cli.parse_args()
    print(run(args.root,args.generate,args.verify_pixels)["probes"])
