"""Independent rematch, frozen finish294 policies, two paired golden boards per start."""
from contextlib import contextmanager
from unittest.mock import patch
import subprocess
import sys
from datetime import datetime

import numpy as np

from strategy_v2 import finish294_trial as prior
from strategy_v2.finish294 import ROOT,read,sha
from strategy_v2.pulse_data import save
from strategy_v2.rematch294_score import ARMS,SETS,OFFSETS,BOOT_SEED,REPS,outcomes,results

base,metric = prior.base,prior.metric
OUT = ROOT/"results/rematch294"
PLAN,SEAL = OUT/"plan.json",OUT/"seal.json"
SOURCE = "d38d9f673a9c3b00adab5678b9bdeaed411f5bcae196f2acadd8501737b71554"


def protocol():
    if sha(prior.SEAL)!=SOURCE or read(prior.SEAL)!=prior.seal():
        raise ValueError("original deployment seal changed")
    previous = read(prior.PLAN)
    ids = [s+offset+i for s,_,n in SETS.values() for offset in (0,*OFFSETS) for i in range(n)]
    if len(set(ids))!=len(ids) or min(ids)<61000000 or max(ids)>=63000000:
        raise ValueError("schedule collision")
    files = ("rematch294_trial","rematch294_score","finish294_trial","finish294_eval",
             "finish294_preflight","shift294_trial","shift294_eval")
    return dict(source=SOURCE,files={name:sha(ROOT/(name+".py")) for name in files},
        roles=previous["roles"],arms=previous["arms"],fields=previous["fields"],
        decision=previous["deployment"],operation=previous["operation"],
        ticks=previous["ticks"],dt=previous["dt"],sets={k:list(v) for k,v in SETS.items()},
        tiebreak_offsets=list(OFFSETS),bootstrap=dict(draws=REPS,seed=BOOT_SEED),
        primary="Frozen cart36 vs whole on jointly valid external games across fixed and noise. "
          "No changes to regular policy, opponent pool, guarded arena, camera PPO golden policy, "
          "controller memory, motion safety or replay. Shared extra boards at regular seed +800000 "
          "and +1600000 with the same sides and opponents. On a regulation draw average their two "
          "win indicators and two whole-match alert indicators equally within that start; a golden "
          "draw does not win. A tie requires both valid tiebreaks. Sum denominators over starts only. "
          "Use 16384 paired resamples of whole board clusters separately within each domain. "
          "Keep prior conservative 97.5 percent two-sided interval per candidate vs whole. "
          "Require lower > 0, no net extra expected alert games, and full valid replay agreement. "
          "Report the 95 percent sensitivity interval too. No fitting or threshold selection.",
        secondary="Blind36 vs whole, each individual golden board using same eligible starts, "
          "regular only external, fixed and noise individually, candidate-specific healthy pairs, "
          "and regulation only for four internal self-play rivals. Do not pool with earlier studies.")


def seal():
    if read(PLAN)!=protocol():
        raise ValueError("rematch plan mismatch")
    return dict(plan=sha(PLAN),source=SOURCE)


def schedule(which):
    # Reuse the fixed +800000 tiebreak mapping inside strategy_trials.trial.
    if which!="gold2":
        return OUT,SETS
    return OUT/"alternate",{k:(s+OFFSETS[1]-800000,dr,n) for k,(s,dr,n) in SETS.items()}


@contextmanager
def use(which):
    folder,sets = schedule(which)
    memory = prior.Memory()
    common = dict(ARMS=prior.ARMS,SETS=sets,OUT=folder,SEAL=SEAL,seal=seal,decide=memory)
    with patch.multiple(base,**common),patch.multiple(metric,**common):
        yield memory


def preflight():
    from strategy_v2.finish294_preflight import verify
    from strategy_v2.shift294_check import fixture
    verify()
    groups = {}
    with use("play"):
        protocol()
        for tag in SETS:
            np.testing.assert_array_equal(np.bincount(base.layout(tag)["repeat"]),[192]*3)
        d,g = fixture()
        d.update(gold_winner=np.column_stack((g["winner"],1-g["winner"])),
                 gold_health=np.zeros((384,2),int),
                 gold_fouls=np.stack((g["foul_counts"],np.zeros_like(g["foul_counts"])),1))
        groups["fixed"] = outcomes(d)
        d["board"] = base.layout("noise")["board"]
        groups["noise"] = outcomes(d)
    trial = results(groups)
    assert trial["primary"]["n"]==768
    assert trial["primary"]["arms"]["whole"]["wins"]==384
    assert trial["primary"]["arms"]["whole"]["alerts"]==384
    assert trial["selfplay"]["n"]==384
    for j,kind in enumerate(("gold","gold2")):
        with use(kind):
            protocol()
            for tag in SETS:
                expected = SETS[tag][0]+OFFSETS[j]+np.arange(24)
                np.testing.assert_array_equal(np.unique(base.layout(tag)["board"])+800000,expected)
    print("Two-gold and memory checks passed",flush=True)


def freeze(p,v):
    OUT.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        save(p,v)
    if read(p)!=v:
        raise ValueError("refusing to modify existing plan")
    print(p.name,sha(p),datetime.now().isoformat(),flush=True)


def main():
    task, = sys.argv[1:]
    if task in ("all","plan"):
        preflight()
        freeze(PLAN,protocol())
        freeze(SEAL,seal())
        if task=="all":
            for tag in SETS:
                for k in ("play","gold","gold2"):
                    print("starting",k,tag,datetime.now().isoformat(),flush=True)
                    subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.rematch294_trial",k+"-"+tag],
                                   check=True)
        return
    kind,tag = task.split("-")
    if kind not in ("play","gold","gold2") or tag not in SETS:
        raise ValueError(task)
    if read(SEAL)!=seal():
        raise ValueError("invalid worker seal")
    with use(kind) as mem:
        base.worker("play" if kind=="play" else "gold",tag)
        mem.check(4 if kind=="play" else 0)


if __name__=="__main__":
    main()
