"""Replay four additional layouts without tuning the predictor or changing the actor."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path

from hardware_v3.stop.log import check
from . import contact_view as cv, push_memory as pm
from .contact_view_scene import LAYOUTS

CASES = LAYOUTS[1:]


def trial(raw, case, pixels):
    d = json.loads(raw)
    check(d.get("layout") == case and case in CASES and d["ticks"] == 18, "wrong board")
    if pixels:
        cv.audit(d, verify_pixels=True)
    report = pm.evaluate(raw)
    return dict(input_sha256=report["input_sha256"], weights=d["weights"],
                initial_hits=len(d["packets"][0]["pieces"]),
                first_ms=next(c["ms"] for c in d["reference"]["contacts"] if c["plate"]),
                scores=report["scores"])


def combine(results):
    check(tuple(results) == CASES and all(r["weights"] == results[CASES[0]]["weights"]
                                         for r in results.values()), "different detectors")
    output = {}
    for name in results[CASES[0]]["scores"]:
        groups = [r["scores"][name]["after"]["all"] for r in results.values()]
        z = {k:sum(m[k] for m in groups) for k in ("hits", "n", "extra")}
        z["correct"] = None if name == "stock" else sum(m["correct"] for m in groups)
        output[name] = z
    return dict(source="synthetic", sent_frames=0, trials=pm.TRIALS, cases=results, after=output)


def run(folder, generate=False, pixels=False, summarize=False):
    results = {}
    dest = folder/"summary.json"
    if generate:
        check(not folder.exists(), "output folder exists")
    with cv.closed_loop.models() if generate else nullcontext() as root:
        for case in CASES:
            path = folder/(case+".json")
            if generate:
                cv.write(path, cv.generate(root, layout=case), compact=True)
            r = results[case] = trial(path.read_bytes(), case, pixels or generate)
            print(case, r["initial_hits"], r["first_ms"],
                  {a:s["after"]["all"]["hits"] for a,s in r["scores"].items()}, flush=True)
    combined = combine(results)
    if generate or summarize:
        cv.write(dest, combined)
    check(combined == json.loads(dest.read_bytes()), "results disagree")
    return combined


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    cli.add_argument("--verify-pixels", action="store_true")
    args = cli.parse_args()
    print(run(args.folder, args.generate, args.verify_pixels, args.summarize)["after"])
