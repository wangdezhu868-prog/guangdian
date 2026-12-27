"""Measure single-history NumPy inference on calibration data, without holdout access."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from strategy_v2.watch_alt import Conservative
from strategy_v2.watch_alt_data import ALT,load,join,split,digest,save


def run():
    observer=Conservative()
    d=join(load("train"),load("random"))
    _,v=split(d)
    x=d["x"][v]
    phase=d["stage"][v]
    batch=observer.propose(x,phase)
    for _ in range(12): observer.propose(x[:1],phase[:1])
    times=[]
    single=[]
    for i in range(len(x)):
        begin=perf_counter_ns()
        single.append(observer.propose(x[i:i+1],phase[i:i+1]))
        times.append((perf_counter_ns()-begin)*1.e-3)
    peak=0.
    for k in batch:
        got=np.concatenate([item[k] for item in single])
        if k in ("status","support"):
            peak=max(peak,float(np.max(abs(got-batch[k]))))
        else: np.testing.assert_array_equal(got,batch[k])
    assert peak<1.e-10
    return dict(scope="Single-history NumPy CPU probabilities and action mask, no cameras or motor calls.",
          model=digest(ALT/"fit.json"),script=digest(Path(__file__)),
          numpy=np.__version__,rows=len(x),action_mismatches=0,max_abs_error=peak,
          size_bytes=(ALT/"weights.npz").stat().st_size,
          us_p50_p95_p99=np.percentile(times,[50,95,99]).tolist())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=ALT/"bench.json")
    stats=run()
    save(cli.parse_args().out,stats)
    print(stats)
