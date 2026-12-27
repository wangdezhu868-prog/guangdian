"""New paired whole-match test, using the unchanged guarded shift294 worker.

Run from a fresh pinned Python process. The all command is intentionally
separate from CPU-only plan and check. Each GPU job has a dedicated worker.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import sys
import subprocess
from unittest.mock import patch

import numpy as np

from strategy_v2 import shift294_trial as base
from strategy_v2 import shift294_eval as metric
from strategy_v2 import duel294_trial as previous
from strategy_v2.duel294_live import predict as blind
from strategy_v2.finish294 import (
    OUT as MODELS,ROOT,choose_command,predict,read,sha)
from strategy_v2.pulse_data import save

# Capture the *original* local proposal provider before process-local binding.
SHIFT_PROPOSE = base.decide
SHIFT_SEAL = base.SEAL
SHIFT_SETS = dict(base.SETS)
SHIFT = "efc41dd727609884a7be31b5560003d34b08aeda7e500b96a3daafb2e3d96f4f"
OUT = MODELS/"deployment"
PLAN,SEAL = OUT/"plan.json",OUT/"seal.json"
SETS = {"fixed":(53010000,False,24),"noise":(53020000,True,24)}
ARMS = ("whole","cart36","blind36","replay")
CART = "7405f0538d759c4e3c7729c1a468531d378b0cdfca59d7ec3eb2a7a46991ee66"
DUEL = "401c1d693008fa3780b30f006b2505166e7badb6b267514dbed8e7cb07e54bdf"


def protocol():
    if (sha(MODELS/"model.json")!=CART or sha(previous.SEAL)!=DUEL or
        read(previous.SEAL)!=previous.seal() or sha(SHIFT_SEAL)!=SHIFT):
        raise ValueError("frozen policies or dependencies changed")
    for name,expected in read(SHIFT_SEAL)["files"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError("frozen shift294 provider changed "+name)
    model = read(MODELS/"model.json")
    if (model["selected"]!="cart" or model["weights"]["cart.npz"]!=sha(MODELS/"cart.npz")
        or model["plan"]!=sha(MODELS/"plan.json")):
        raise ValueError("wrong trained CART model")
    for name,key in read(MODELS/"plan.json")["source"].items():
        if sha(ROOT/name)!=key:
            raise ValueError("trained policy code changed "+name)
    earlier = [s+j+offset for study in (SHIFT_SETS,previous.SETS)
               for s,_,n in study.values() for j in range(n) for offset in (0,800000)]
    boards = [s+j+offset for s,_,n in SETS.values() for j in range(n) for offset in (0,800000)]
    if len(set(boards))!=len(boards) or set(boards).intersection(earlier+model["training_boards"]):
        raise ValueError("layout overlap")
    proto = read(base.PLAN)
    files = ["finish294_trial.py","finish294_eval.py","finish294_preflight.py",
             "finish294.py","duel294_live.py","results/duel294/blind.onnx",
             "results/duel294/blind.json","results/finish294/cart.npz","results/finish294/model.json",
             "results/shift294/seal.json","results/duel294/deployment/seal.json"]
    return dict(files={f:sha(ROOT/f) for f in files},sets={k:list(v) for k,v in SETS.items()},
       arms=list(ARMS),roles=proto["roles"],fields=proto["fields"],ticks=proto["ticks"],dt=proto["dt"],
       operation=proto["operation"],outcome=proto["outcome"],primary=proto["primary"],
       deployment="At 36 s choose the frozen CART's whole/early_tree/anticipate identity once. "
        "Use that controller's live local decision on every one of 36/60/90 s. "
        "Blind36 is eligible at 60/90 s only after a nonzero blind request at 36 s. "
        "Eligibility tests the first request, not the resulting physical mode. "
        "If the first request is zero, continue whole permanently. Otherwise reevaluate blind "
        "at both later times even after a zero follow-up. All arms return to the frozen "
        "whole policy at 102,105,111 s with their own live prefixes. "
        "Positive requests trigger the shared 64-tick motion guard.",
       end_points="For each comparison require strictly positive 97.5% two-sided stratified "
        "paired bootstrap lower bound on final win difference, no net extra match alert games "
        "including played gold, and exact valid replay. No promotion on secondary contrasts.",
       sensors="No policy sees board index, policy role, gold, actual score, future choices, "
        "physical state or a controller tag of an opposing robot. Blind excludes only the added "
        "counterfactual response head from auxiliary loss and valuation.",
       group="Two domains, regular seed +800000 for PPO shared gold. "
        "Report four-way healthy primary, pairwise sensitivity, internal regulation and "
        "external regulation. Repeat rotates by layout across whole/cart36/blind36.")


def seal():
    if read(PLAN)!=protocol():
        raise ValueError("trial plan changed")
    return dict(plan=sha(PLAN),cart=CART,duel=DUEL,shift=SHIFT)


class Memory:
    """One independent state per batch row. No access to future or other branches.

    Both shift294's live path() and its CPU verifier run the same ordered calls
    36,60,90 for all rows of one rewind slot before the next 36s snapshot.
    """
    def __init__(self,source=SHIFT_PROPOSE,selector=predict,gate=blind):
        self.source,self.selector,self.gate = source,selector,gate
        self.next = 0
        self.calls = 0
        self.batches = 0
        self.controller = None
        self.enabled = None

    def __call__(self,x,plan):
        n = len(x)
        now = (36.,60.,90.)[self.next]
        if x.shape!=(n,11,58) or plan.shape!=(n,16) or n!=576 or x.dtype!=np.float32 or plan.dtype!=np.float32:
            raise ValueError("expected one complete ordered worker slot of 576 local tapes")
        clock = now+np.arange(-10,1)*.6
        if not np.allclose(x[:,:,20]*120,clock[None],atol=.0001,rtol=0):
            raise ValueError(f"unexpected observation order, expected {now}s")
        b = self.gate(x,plan,"blind")
        if self.next==0:
            self.controller = self.selector(x,plan,method="cart").copy()
            self.enabled = (b!=0).copy()
            self.batches += 1
        a = choose_command(self.controller,self.source(x,plan))
        answer = np.column_stack((np.zeros(n,np.int64),a,np.where(self.enabled,b,0)))
        if (answer.shape!=(n,3) or answer.dtype.kind not in "iu" or not np.isin(answer,np.arange(5)).all()
            or answer[x[:,-1,6]<.5].any()):
            raise ValueError("invalid or stale intervention")
        self.next = (self.next+1)%3
        self.calls += 1
        return answer

    def check(self,branches):
        if self.next!=0 or self.batches!=branches or self.calls!=3*branches:
            raise RuntimeError(f"{self.calls} requests in {self.batches} batches, expected {branches} batches")


@contextmanager
def bound():
    """Patch only this worker's data providers. Preserve physics and all controls."""
    memory = Memory()
    common = dict(ARMS=ARMS,SETS=SETS,OUT=OUT,SEAL=SEAL,seal=seal,decide=memory)
    with patch.multiple(base,**common),patch.multiple(metric,**common):
        yield memory


def freeze(path,doc):
    OUT.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        save(path,doc)
    if read(path)!=doc:
        raise ValueError("existing lock differs")
    print(path.name,sha(path),flush=True)


def main():
    task, = sys.argv[1:]
    if task in ("check","plan","all"):
        from strategy_v2.finish294_preflight import verify
        verify()
        if task=="check":
            return
        freeze(PLAN,protocol())
        freeze(SEAL,seal())
        if task=="all":
            for tag in SETS:
                for kind in ("play","gold"):
                    subprocess.run([sys.executable,"-B","-m","strategy_v2.finish294_trial",
                                   kind+"-"+tag],check=True)
            subprocess.run([sys.executable,"-B","-m","strategy_v2.finish294_eval"],check=True)
        return
    kind,tag = task.split("-")
    if kind not in ("play","gold") or tag not in SETS:
        raise ValueError(task)
    if read(SEAL)!=seal():
        raise ValueError("deployment seal mismatch")
    with bound() as state:
        base.worker(kind,tag)
        state.check(4 if kind=="play" else 0)


if __name__=="__main__":
    main()
