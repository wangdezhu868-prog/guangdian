"""Study entry point. Only --collect starts the separate CUDA worker."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
from strategy_v2.g13_plan import BASES,OUT,SEEDS,checked,read,save,design,folder


def prepare():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from strategy_v2.g13_preflight import preflight
    reference=preflight()
    protocol=design()
    save(OUT/"preflight.json",dict(protocol=protocol,fixtures=reference,
         inspection="Synthetic guard cases and CPU mock tick, calibrated against G12 actual camera prefixes. No G13 match data or CUDA execution."))
    print("Locked",protocol)


def run(base,collect):
    protocol=design()
    checked(read(OUT/"preflight.json")["protocol"]==protocol,"Run --prepare first")
    out=folder(base)
    if collect:
        env=dict(os.environ,OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
        print("Starting isolated CUDA worker",base,flush=True)
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.g13_gpu","--base",base],
                 cwd=Path(__file__).resolve().parents[1],env=env,check=True)
        print("GPU worker exited",base,flush=True)
    for k in SEEDS:
        if not (out/(k+".json")).exists():
            raise FileNotFoundError(f"{base}: missing {k}. No GPU was requested. Use --collect to execute.")
    from strategy_v2.g13_report import main as report
    from strategy_v2.g13_check import verify
    report(base)
    verify(base)
    print(out/"README.md",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true",help="CPU G12 acceptance tests and protocol freeze.")
    mode.add_argument("--collect",action="store_true",help="Run missing CUDA archives, then CPU verification.")
    parser.add_argument("--base",choices=(*BASES,"both"),default="ppo")
    a=parser.parse_args()
    if a.prepare:
        prepare()
    else:
        for b in BASES if a.base=="both" else (a.base,):
            run(b,a.collect)
