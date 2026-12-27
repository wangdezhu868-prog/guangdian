"""Orchestrate isolated G15 subprocesses. No CUDA unless explicitly requested."""
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
import subprocess


def main():
    p=ArgumentParser()
    action=p.add_mutually_exclusive_group()
    action.add_argument("--prepare",action="store_true",help="Lock files and test G12 replay on CPU")
    action.add_argument("--collect",action="store_true",help="Run missing CUDA batches, then CPU report and recount")
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    steps=["audit"] if args.prepare else (["gpu"] if args.collect else [])+["report","check"]
    for job in steps:
        env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUTF8="1")
        if job!="gpu":
            env["CUDA_VISIBLE_DEVICES"]=""
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.g15_"+job],env=env,cwd=root,check=True)
    if not args.prepare:
        print("CPU recount complete. Optional offline bundle: python -B -m strategy_v2.g15_review")


if __name__=="__main__":
    main()
