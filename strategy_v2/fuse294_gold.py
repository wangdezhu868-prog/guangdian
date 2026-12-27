"""Independent frozen G18 transfer onto existing fuse294 regulation results and exact gold starts."""
import os
import subprocess
import sys
import numpy as np
from strategy_v2.g18_run import ROOT,OUT as G18,seal as g18_seal,read,put,check,sha
from strategy_v2.stable294_gold import ROLES as KEEP,KEYS

SRC=ROOT/"results/fuse294"
OUT=ROOT/"results/fuse294_gold"
LOCK=OUT/"plan.json"
SEEDS={"fixed":38900000,"noise":38910000}
BASE={"fixed":38100000,"noise":38110000}
LAYOUTS=96
N=2*LAYOUTS*len(KEEP)
PLANS=("whole","mean_gate","fused")
BOOT=16384
RNG=389294
G18_REF="dd13f441b5c5281fbc675b428bb724be49de420ab7b854fc8c940fff5b4473a5"


def old(tag):
    m=read(SRC/(tag+"_gold.json"))
    check((m["seed"],m["dr"],m["n"],m["rivals"],m["plan"])==
          (SEEDS[tag],tag=="noise",96,list(KEEP),sha(SRC/"design.json")),"Old gold schedule")
    check(m["sha"]==read(G18/"plan.json")["ppo_sources"],"PPO source drift")
    check(m["info"]==read(SRC/"design.json")["geometry"],"Existing engine")
    d={k:np.asarray(v) for k,v in m["result"].items()}
    check(set(d)==set(KEYS) and d["valid"].shape==(N,) and d["valid"].all() and not d["health"].any(),"Old gold invalid")
    return d


def design():
    check(g18_seal()==G18_REF,"G18 changed")
    original=read(SRC/"design.json")
    roster=original["roles"]
    check(original["engine"]==read(G18/"engine.json") and original["engine"]["guarded_version"]==1,"Guard")
    check(roster[:8]==list(KEEP) and original["sets"]=={t:[BASE[t],t=="noise",96] for t in SEEDS},"Roles")
    for k,h in original["files"].items():
        check(sha(ROOT/k)==h,"Prior source "+k)
    final=read(SRC/"report.json")
    check(final["stable"] and final["seal"]==sha(SRC/"comparison.json"),"Original replay")
    sources={}
    for tag in SEEDS:
        old(tag)
        folder=SRC/tag
        record=read(folder/"results.json")
        check(final["sources"][tag]==sha(folder/"results.json") and record["seal"]==final["seal"],"Prior report")
        check(record["proof"]["gold"]==sha(SRC/(tag+"_gold.json")),"Paired source")
        check(all(sha(folder/(k+".npz"))==record[k] for k in ("choices","outcomes","output")),"Frozen choices")
        sources[tag]=dict(record=final["sources"][tag],manifest=sha(folder/"manifest.json"),gold=record["proof"]["gold"])
    source=("fuse294_gold","fuse294_gold_gpu","fuse294_gold_eval","fuse294_trial","fuse294_eval","fuse294_metrics",
            "stable294_gold_gpu","stable294_gold","stable294_gold_eval","g18_run","g18_eval","g18_live","g18_data")
    return dict(g18=G18_REF,regular=sha(SRC/"report.json"),old=sha(SRC/"design.json"),inputs=sources,
        source={k:sha(ROOT/(k+".py")) for k in source},engine=original["engine"],geometry=original["engine"]["geometry"],
        ppo_sources=read(G18/"plan.json")["ppo_sources"],roles=list(KEEP),gold=SEEDS,regulation=BASE,layouts=96,n=N,
        candidates=list(PLANS),bootstrap=[RNG,BOOT],
        scope="Prior fuse294 regulation and PPO reference already scored. Held transfer only, not a new independent training test. No changes to G18 weights or gate. Reset all gold periods on regulation seed +800000, camera candidate vs lidar rival, shared pose, guarded M294, same DR config and 13850 DR seed.",
        primary="whole+G18 versus whole+PPO. Actual lone first goal counts as a win on frozen regulation draws only. Simultaneous and no score are nonwins. Paired difference on all healthy selected regulation starts. Any missing, invalid or drifting gold pair blocks inference. Keep all regular exclusions in CSV; missing net bounds plus common and ten-leaf sensitivity. One estimate, 95% stratified percentile interval.",
        secondary="mean_gate+G18 versus whole+PPO on both selected paths valid, with paired decomposition into regular strategy change with PPO gold and gold substitution on mean_gate draws. Descriptive only.",
        exploratory="fused+G18 versus whole+PPO, within-plan draws, all-gold and four distinct rival controllers. 8 original regular roles retained. br2/mirror/defender and raid/buzzer/shadow share gold controllers. New role-specific tests unsupported.",
        verify="Two real fresh GPU periods per key. Compare fresh PPO to historical PPO across seven fields exactly, check pre-intervention state and opponent command, verify 400-step passes and terminal scores. Risk counts own flags in regulation and, on ties only, gold. No promotion with replay drift, capacity failure, nonpositive primary lower interval, increased full alert games or a nonpositive physics domain. No automated deployment.")


def seal():
    check(read(LOCK)==design(),"Transfer design mismatch")
    return sha(LOCK)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["lock","dry","collect","fixed","noise","final"])
    task=p.parse_args().task
    if task=="lock":
        OUT.mkdir(exist_ok=True)
        put(LOCK,design())
        print("Registered",seal())
        return
    if task=="dry":
        from strategy_v2.fuse294_gold_eval import dry
        dry()
        return
    stamp=seal()
    if task=="final":
        from strategy_v2.fuse294_gold_eval import evaluate
        evaluate(stamp)
        return
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONUTF8="1")
    for tag in SEEDS if task=="collect" else (task,):
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.fuse294_gold_gpu",tag],cwd=ROOT.parent,env=env,check=True)
    print("GPU complete. CPU final may run independently.",flush=True)


if __name__=="__main__":
    main()
