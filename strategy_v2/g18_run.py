"""G18 protocol, CPU audit and isolated guarded CUDA launcher."""
import os
import subprocess
import sys
from strategy_v2.g18_data import ROOT,OUT,SOURCES,KEEP,read,put,check,sha
from strategy_v2.g18_live import WEIGHTS

SEEDS={"fixed":45_710_000,"noise":45_720_000}
LAYOUTS=96
N=2*LAYOUTS*len(KEEP)
ARMS=("ppo","g18","g18_repeat","ppo_repeat")
BOOT=16384
BSEED=182983
FIT_SHA="23a57ce182eaf33636cd7d9de9feabfcad501de3cdbd7d35da97ad747f889267"
LOCK=OUT/"plan.json"


def register():
    check(sha(OUT/"fit.json")==FIT_SHA,"Frozen fit")
    fit=read(OUT/"fit.json")
    t=read(OUT/"training.json")
    check(fit["spec"]==sha(OUT/"training.json") and fit["predictions"]==sha(OUT/"predictions.npz"),"Predictions")
    for name,h in t["files"].items():
        check(sha(ROOT/(name+".py"))==h,"Changed training source "+name)
    for source in SOURCES:
        check(t["source"][source]==sha(OUT.parent/source/"verified.json"),"Changed historical source")
    for key in WEIGHTS:
        check(sha(OUT.parent/key)==fit["weights"][key],"Vision model")
    for k,h in fit["models"].items():
        check(sha(OUT/(k+".npz"))==h,"G18 model "+k)
    trained=set(fit["boards"])|set(read(OUT.parent/"g11/fit.json")["boards"])
    for seed in SEEDS.values():
        requested=set(range(seed,seed+LAYOUTS))
        check(not requested&trained and seed>44_000_000,"Reused test seeds")
        trained.update(requested)
    src=("g18_run","g18_gpu","g18_eval","g18_live","g18_data","g18_fit","stable294_gold_gpu",
         "stable294_guarded","stable294_capacity","stable294_engine","stable294_sparse","stable294_rows",
         "stable294","strategy_trials","match_runner","arena_v2","mini_geometry","mini_kernels","closing",
         "g7_options","g5_option","g8_inputs","g10_inputs","g10_window","g10_lane","g11_policy","g15_live",
         "skills","hysteresis_switcher","belief","opponent_model","obs_builder")
    prior=read(OUT.parent/"stable294/fixed_gold.json")
    for file,d in prior["sha"].items():
        check(sha(ROOT.parent/file)==d,file)
    return dict(models=fit["models"],fit=FIT_SHA,rule=fit["rule"],source={k:sha(ROOT/(k+".py")) for k in src},
        ppo_sources=prior["sha"],geometry=prior["info"]["geometry"],roles=list(KEEP),sets=SEEDS,layouts=LAYOUTS,
        worlds_per_batch=N,dr_seed=13850,engine="strategy_v2.stable294_guarded:install",arms=list(ARMS),
        candidate="G11 camera first opportunity at 3.00 or 3.60 seconds. Predict alternative rival command paths and net outcome using frozen ExtraTrees. Only request fastest eligible original option if estimated net win gain exceeds 0.75 times positive incremental flag probability. Rejecting an early offer leaves PPO for the game. No holdout tuning.",
        design="Two independent domains, 96 boards each, two colors, four distinct opposing controllers. Same 294mm Mini, shared pose. Candidate camera, rival lidar as stable294_gold. No mirrored additions. Pair full-period reset same seeds, PPO and G18 twice each. Reverse ABBA treatment order between domains. Keep all endpoints and validate recorded temporal prefixes and no-ops.",
        primary="First G18 minus first PPO pure wins. Lone first goal by 60s is a win. Simultaneous and unscored are nonwins. All scheduled starts including passes. Cluster on board and resample independently within each domain. No replay or component test can substitute.",
        inference=dict(draws=BOOT,seed=BSEED,interval=[.025,.975]),
        safety="Refuse promotion on replay drift, solver alerts, missing or invalid starts, nonpositive lower primary confidence bound, nonpositive point in either domain or either color, or any rise in pooled own flag games. No automatic deployment.",
        secondary="Report reaction forecasts only on actual interventions with observed paired paths. Compare with training priors, all four opponents, timing, flags and repeated runs. Opponent future commands are evaluation labels only.")


def seal():
    check(read(LOCK)==register(),"Lock mismatch")
    return sha(LOCK)


def ordered(tag):
    return ARMS if tag=="fixed" else ("g18","ppo","ppo_repeat","g18_repeat")


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("lock","collect","fixed","noise","final"))
    task=parser.parse_args().task
    if task=="lock":
        put(LOCK,register())
        print("G18 registered",seal())
        return
    protocol=seal()
    if task=="final":
        from strategy_v2.g18_eval import evaluate
        evaluate(protocol)
        return
    env=dict(os.environ,PYTHONUTF8="1",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
    for tag in SEEDS if task=="collect" else (task,):
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.g18_gpu",tag],cwd=ROOT.parent,env=env,check=True)
    print("G18 GPU complete. Run g18_run final for CPU audit.",flush=True)


if __name__=="__main__":
    main()
