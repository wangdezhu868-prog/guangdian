"""G17 confirmatory protocol. No training or device import in the launcher."""
import argparse
import os
import subprocess
import sys
import re
from pathlib import Path
from strategy_v2.g12_plan import ROOT,save,read,digest,checked,N,RIVALS_,LAYOUTS,EXTRA,FT,END,RECORD,SHAPE
from strategy_v2.g15_live import WEIGHTS
from strategy_v2.g16_stability import engine_files

OUT=ROOT/"results/g17"
OLD=ROOT/"results/g16"
SEED=32_710_000
DR=32_719_003
TAGS=("main_A","main_B","random_A","random_B")
ARMS=("ppo","ppo_repeat","vision","vision_repeat")
ENGINE="strategy_v2.stable294_engine:install"
LOCK=("g17_run.py","g17_gpu.py","g17_eval.py","g17_check.py","g16_stability.py","g15_live.py","g13_gpu.py",
      "g13_policy.py","g12_audit.py","g12_report.py","g11_data.py","g11_report.py","g11_policy.py",
      "g10_inputs.py","g10_lane.py","g10_data.py","g10_window.py","g9_gpu.py","g9_design.py","g8_live.py",
      "g8_inputs.py","g7_options.py","g5_option.py","exit_rollout.py","mini_geometry.py","arena_v2.py",
      "stable294.py","stable294_engine.py","stable294_sparse.py","stable294_rows.py","results/g11_audit/mirror.py")


def independence():
    requested=set(range(SEED,SEED+LAYOUTS))
    registry={}
    for i in range(3,17):
        parent=OUT.parent/f"g{i}"
        for pattern in ("**/plan.json","**/fit.json","**/design.json","**/training.json"):
            for f in sorted(parent.glob(pattern)):
                text=f.read_text("utf8")
                values=set(map(int,re.findall(r"(?<![\w.])\d{7,9}(?![\w.])",text)))
                checked(not any(SEED-5000<=v<SEED+LAYOUTS for v in values),"Potential seed block overlap "+str(f))
                registry[f.relative_to(OUT.parent).as_posix()]=digest(f)
    for f in (OLD/"fit.json",OUT.parent/"g11/fit.json"):
        checked(requested.isdisjoint(read(f)["boards"]),"Training overlap")
    return registry


def lock():
    OUT.mkdir(exist_ok=True)
    old=read(OLD/"verified.json")
    checked(old["protocol"]==digest(OLD/"plan.json"),"G16 protocol")
    fit=read(OLD/"fit.json")
    weights={name:digest(OUT.parent/name) for name in WEIGHTS}
    checked(all(fit["weights"][k]==h for k,h in weights.items()),"Changed vision model")
    for name in ("report.json","engine.json","pairs.csv","geometry.json","fit.json"):
        checked(old["files"][name]==digest(OLD/name),name)
    engine=read(OLD/"engine.json")
    checked(engine["patch"]["entry"]==ENGINE,"Wrong engine")
    engine_files(engine)
    for name,sha in read(OUT.parent/"g11/plan.json")["simulator"].items():
        checked(digest(ROOT.parent/name)==sha,"Changed simulator "+name)
    specs=dict(seed=SEED,layouts=LAYOUTS,dr=DR,batches=list(TAGS),batch=N,opponents=list(RIVALS_),
        arms=list(ARMS),source={k:digest(ROOT/k) for k in LOCK},weighted=weights,registry=independence(),
        confirm_after=digest(OLD/"verified.json"),engine=engine["settings"],entry=ENGINE,
        candidate="Exactly G16 vision = G11 frozen vision, no G12 100mm screen. Active, eligible and no estimated own contact. G11 advantage >.08, fastest available skill 0,2,10. Query only t20 and, if no early intervention, t24. No other change. Reuse VisionPrefix, never invoke a spoil action. No fitting or threshold sweep.",
        primary="Only first vision vs first PPO, within-start difference in pure first-goal wins by 60s. One denominator of all eligible intact base boards, including no-ops. Any own simulated foul flag counts once. Simultaneous or unscored are nonwins. G16 was discovery and is never pooled.",
        integrity="Two independent executions of each controller from exactly the same t20 restored snapshot. Same bidirectional plate size 294mm, shared localization, camera rival. Paired within layout, domain, color, opponent and mirror. Interleave ABBA executions, reversed in random domain. Audit both pairs and no-action agreement. Auxiliary pressure is not observed by the selector.",
        bootstrap=dict(seed=240129,draws=16384,cluster="Base layout. Drop whole cluster on any bad arm. 40 correlated starts per cluster.",quantiles=[.025,.975]),
        review="Shadow only. For review require 48 intact layouts, 95% lower bound >0 on the single primary, positive points in main, random, red, white, A, B and raid+buzzer combined, no increase in flags, both controllers repeat with identical sampled physical bits, outcomes and risks, identical control endpoints on passes. No promotion by a subgroup or repeat.",
        secondary="Matched repeat executions, flag difference, intervention transitions, per-opponent, timing and mirror strata are diagnostic. No auto-deployment.")
    save(OUT/"plan.json",specs)
    return digest(OUT/"plan.json")


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument("--prepare",action="store_true")
    group.add_argument("--collect",action="store_true")
    args=p.parse_args()
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONUTF8="1")
    cmd=[sys.executable,"-B","-u","-m"]
    if args.collect:
        subprocess.run(cmd+["strategy_v2.g17_gpu"],cwd=ROOT.parent,env=env,check=True)
    env["CUDA_VISIBLE_DEVICES"]=""
    subprocess.run(cmd+["strategy_v2.g17_eval"]+(["--prepare"] if args.prepare else []),cwd=ROOT.parent,env=env,check=True)


if __name__=="__main__":
    main()
