"""Entry point. No GPU by default; --collect only on a separate clean archive."""
from argparse import ArgumentParser
import os
import subprocess
import sys
from pathlib import Path


def main():
    p=ArgumentParser()
    p.add_argument("--collect",action="store_true",help="Run missing locked CUDA batches before CPU analysis.")
    args=p.parse_args()
    cwd=Path(__file__).resolve().parents[1]
    for name in (["gpu"] if args.collect else [])+["report","detail","check"]:
        env=dict(os.environ,OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
        if name!="gpu":
            env["CUDA_VISIBLE_DEVICES"]=""
        subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.g12_"+name],cwd=cwd,env=env,check=True)


if __name__=="__main__":
    main()
