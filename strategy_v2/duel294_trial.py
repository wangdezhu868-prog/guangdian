"""Reuse the exact shift294 guarded worker with two pre-trained action heads.

Each GPU worker binds its own provider and paths for one process only. No
existing files, policy logic, thresholds, solver or motion rules are edited.
"""
from contextlib import contextmanager
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from strategy_v2 import shift294_trial as shift
from strategy_v2 import shift294_eval as metrics
from strategy_v2.duel294_live import predict
from strategy_v2.pulse_data import ROOT,digest,read,save

MODEL = ROOT/"results/duel294"
OUT = MODEL/"deployment"
PLAN = OUT/"plan.json"
SEAL = OUT/"seal.json"
SETS = {"fixed":(49000000,False,24),"noise":(49010000,True,24)}
ARMS = ("whole","dueling","blind","replay")
SOURCE = ROOT/"results/shift294/plan.json"
PARENT = "269a9416ec8427651f2d589097c256e068404ce53004d48d9b22f4972d0b1c51"


def protocol():
    if digest(SOURCE)!=PARENT:
        raise ValueError("wrong physical protocol")
    old = read(SOURCE)
    for f,sha in old["files"].items():
        if digest(ROOT/f)!=sha:
            raise ValueError("runner dependency "+f)
    fresh = [s+i+j for s,_,n in SETS.values() for i in range(n) for j in (0,800000)]
    if len(set(fresh))!=len(fresh) or not all(49000000<=q<50000000 for q in fresh):
        raise ValueError("overlapping layouts")
    files = ("duel294_trial.py","duel294_eval.py","duel294_live.py","duel294.py",
             "results/early294/manifest.json","results/duel294/design.json",
             "results/duel294/dueling.json","results/duel294/dueling.onnx",
             "results/duel294/blind.json","results/duel294/blind.onnx")
    return dict(source=PARENT,files={f:digest(ROOT/f) for f in files},
       sets={k:list(v) for k,v in SETS.items()},arms=list(ARMS),roles=old["roles"],
       fields=old["fields"],ticks=old["ticks"],dt=old["dt"],operation=old["operation"],
       decision=old["decision"],outcome=old["outcome"],
       intervention="Whole vs dueling vs blind. Same local tracking input, fresh gate, warning veto, "
        "ensemble and action semantics. Blind removes auxiliary opponent supervision and disables "
        "the predicted distribution as a valuation input. Opponent measurements remain available.",
       primary="Dueling minus whole actual wins among four-way healthy external games pooled "
        "across fixed and randomized domains. Resample paired whole layouts within each domain "
        "16384 times. Report 95% and retain shift294 conservative 97.5% two-sided interval as gate. "
        "Require lower bound > 0, no additional net alert games, exact valid replay.",
       secondary="Dueling minus blind and blind minus whole in the same matched games. "
        "Both report 97.5% intervals. Also report domain-specific, regulation, internal "
        "and pairwise-healthy contrasts descriptively. These contrasts do not authorize promotion.")


def seal():
    if read(PLAN)!=protocol():
        raise ValueError("deployment protocol differs")
    spec = read(MODEL/"design.json")
    if (spec["code"]!=digest(ROOT/"duel294.py") or
        spec["base"]!=digest(ROOT/"results/anticipate294/plan.json") or
        spec["data"]!=read(ROOT/"results/early294/manifest.json")["sha"]):
        raise ValueError("training archive differs")
    ids = {}
    for k in ARMS[1:3]:
        meta = read(MODEL/(k+".json"))
        if meta["protocol"]!=digest(MODEL/"design.json") or meta["onnx"]!=digest(MODEL/(k+".onnx")):
            raise ValueError(k+" checksum")
        ids[k] = meta["onnx"]
    if ids["dueling"]==ids["blind"]:
        raise ValueError("duplicated policy")
    return dict(plan=digest(PLAN),source=PARENT,weights=ids)


def decide(x,plan):
    acts = [np.zeros(len(x),np.int64)]
    for k in ARMS[1:3]:
        act = predict(x,plan,k)
        if (act.shape!=(len(x),) or act.dtype!=np.int64 or
            not np.isin(act,np.arange(5)).all() or act[x[:,-1,6]<.5].any()):
            raise ValueError("unexpected intervention "+k)
        acts.append(act)
    return np.column_stack(acts)


@contextmanager
def bound():
    # No change to physical semantics. Existing layout(), inspector() and worker()
    # resolve these providers from their module at call time. Always restore them.
    common = dict(ARMS=ARMS,SETS=SETS,OUT=OUT,SEAL=SEAL,seal=seal,decide=decide)
    with patch.multiple(shift,**common),patch.multiple(metrics,**common):
        yield


def preflight():
    # Public old holdout decisions serve only to verify the CPU interface.
    with np.load(ROOT/"results/anticipate294/shadow.npz",allow_pickle=False) as f:
        x,p = f["x"],f["plan"]
    slots = [slice(k,k+576) for k in range(0,len(x),576)]
    a = np.concatenate([decide(x[s],p[s]) for s in slots])
    for j,name in enumerate(ARMS[1:3],1):
        with np.load(MODEL/(name+"_hold.npz"),allow_pickle=False) as f:
            np.testing.assert_array_equal(a[:,j],f["actions"])
    stale = x[:24].copy()
    stale[:,-1,6] = 0.
    if decide(stale,p[:24]).any():
        raise ValueError("stale features caused an intervention")
    from strategy_v2.shift294_check import synthetic
    names = metrics.ARMS
    with bound():
        # The existing corruption fixture asserts its original display names.
        with patch.object(metrics,"ARMS",names):
            synthetic()
        for tag,(seed,_,n) in SETS.items():
            d = shift.layout(tag)
            if not np.array_equal(np.unique(d["board"]),np.arange(seed,seed+n)):
                raise ValueError("wrong target range")
            for k in range(3):
                if np.unique(d["board"][d["repeat"]==k]).size!=n//3:
                    raise ValueError("replay allocation")
    if shift.OUT==OUT or metrics.OUT==OUT:
        raise RuntimeError("lost process isolation")
    print("paired CPU replay",len(a),[np.bincount(v,minlength=5).tolist() for v in a.T],flush=True)


def bind(p,value):
    OUT.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        save(p,value)
    if read(p)!=value:
        raise ValueError("existing snapshot differs")
    print(p.name,digest(p),flush=True)


def main():
    task, = sys.argv[1:]
    if task in ("check","plan","all"):
        preflight()
        if task=="check":
            return
        bind(PLAN,protocol())
        bind(SEAL,seal())
        if task=="all":
            for tag in SETS:
                for k in ("play","gold"):
                    subprocess.run([sys.executable,"-B","-m","strategy_v2.duel294_trial",k+"-"+tag],
                                   check=True)
            subprocess.run([sys.executable,"-B","-m","strategy_v2.duel294_eval"],check=True)
    else:
        kind,tag = task.split("-")
        if kind not in ("play","gold") or tag not in SETS:
            raise ValueError(task)
        if read(SEAL)!=seal():
            raise ValueError("missing verified model")
        with bound():
            shift.worker(kind,tag)


if __name__=="__main__":
    main()
