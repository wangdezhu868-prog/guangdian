"""Held-out tournament versus six opponents that themselves change tactics."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace

import warp as wp

from win_lab.device_policy import POLICY_ID
from win_lab.device_search import arr, atomic_json, digests, interval, run_stage
from win_lab.live_device import DEFAULT_MODEL, read_model


# Separate from CEM training, primary blind matches and the freeze-expert trial.
SEED = 75200
LAYOUTS = 8
OPPONENTS = ("switch_raid_return", "switch_lead_lock", "switch_split_score",
             "switch_gate_race", "adaptive_clock", "adaptive_denial")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=DEFAULT_MODEL.parent)
    p.add_argument("--batch",type=int,default=48)
    args = p.parse_args()
    if args.batch < 1:
        p.error("--batch must be positive")
    original = json.loads((args.run/"manifest.json").read_text(encoding="utf8"))
    if original["source_sha256"] != digests():
        raise RuntimeError("The frozen match implementation has changed")
    deployment = json.loads((args.run/"deployment.json").read_text(encoding="utf8"))
    fixed = next(e for e in deployment["all_finalists"] if e["label"]=="best_fixed")
    policies = [read_model(args.run/"best_adaptive.json"),read_model(args.run/"best_switch.json"),
                (fixed["policy_name"],fixed["weights"])]
    unique = []
    mapping = []
    for spec in policies:
        if spec not in unique:
            unique.append(spec)
        mapping.append(unique.index(spec))
    labels = ["best_adaptive","best_switch","best_fixed"]
    directory = args.run/"counterplay"
    directory.mkdir(exist_ok=True)
    schedule = {"first_seed":SEED,"layouts":LAYOUTS,"opponents":OPPONENTS,"labels":labels,
                "mapping":mapping,"profiles":unique,"batch":args.batch,"source_sha256":digests()}
    manifest = directory/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != json.loads(json.dumps(schedule)):
        raise RuntimeError("Saved counterplay schedule differs from this configuration")
    atomic_json(manifest,schedule)
    with wp.ScopedDevice("cuda:0"):
        rows,_,_,_ = run_stage(SimpleNamespace(out=directory,batch=args.batch),"matches",
                               arr([POLICY_ID[name] for name,_ in unique]),arr([w for _,w in unique],float),
                               [POLICY_ID[name] for name in OPPONENTS],LAYOUTS,SEED)
        pairs = {}
        for i,j in ((0,2),(1,2),(1,0)):
            pairs[f"{labels[i]}_minus_{labels[j]}"] = interval(
                rows,LAYOUTS,len(OPPONENTS),0,len(OPPONENTS),mapping[i],mapping[j])
    atomic_json(directory/"comparisons.json",pairs)
    print(json.dumps(pairs,indent=2))


if __name__=="__main__":
    main()
