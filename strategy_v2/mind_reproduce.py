"""Print the experiment plan. --fresh runs it only in an unused output tree."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"strategy_v2"/"results"/"mind"
RIVALS = "buzzer br3 ppo raid br2 shadow mirror defender".split()


def trial(tag, seed, layouts):
    return ["strategy_trials", "--gold", "--arms", "ppo", "--out",
            "strategy_v2/results/mind/"+tag+"_gold", "--seed", str(seed),
            "--layouts", str(layouts), "--opponents", *RIVALS] + (["--dr"] if tag.endswith("dr") else [])


def stages():
    yield "mind_arena randomized --seed 16000000 --layouts 40 --dr".split()
    yield "mind_arena normal --seed 16010000 --layouts 32".split()
    for m in ("mind_net","mind_goal","mind_balance","mind_view"):
        yield [m]
    yield ["mind_eval","self"]
    for tag,seed in (("standard",16200000),("dr",16210000)):
        yield trial(tag,seed,12)
        yield ["mind_eval",tag]
    yield ["mind_report"]
    yield ["mind_confirm","freeze"]
    for tag,seed in (("confirm",16300000),("confirm_dr",16310000)):
        yield trial(tag,seed,16)
        yield ["mind_confirm",tag]
    yield ["mind_confirm","report"]
    yield ["mind_audit"]
    for tag in ("standard","dr","report"):
        yield ["mind_optics",tag]
    for m in ("mind_transfer","mind_effects","mind_uplift","mind_package","mind_bundle"):
        yield [m]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh",action="store_true",help="Require new project copy with empty results/mind")
    a=p.parse_args()
    if a.fresh and OUT.exists() and any(OUT.iterdir()):
        raise SystemExit("Existing experiment files protected. Use a separate project copy with an empty strategy_v2/results/mind directory.")
    for name,*args in stages():
        cmd=[sys.executable,"-u","-m","strategy_v2."+name,*args]
        print(subprocess.list2cmdline(cmd),flush=True)
        if a.fresh:
            subprocess.run(cmd,cwd=ROOT,check=True)


if __name__=="__main__":
    main()
