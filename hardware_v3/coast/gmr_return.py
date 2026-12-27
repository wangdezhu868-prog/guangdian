"""Replay the same 100 mm free-lane tasks with a sampled firmware target."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
import json

import numpy as np

from hardware_v3.electronics.gmr import smooth
from . import return_study as servo

SPECS=(("skill150",1.8),("skill40",1.8),("profile40",1.),("profile150",1.))
MODES=("sample","stock","zero")
PHASE=(1,2)


class Target:
    """Sample the previous step's request, with the first new value at 5 or 10 ms."""
    def __init__(self,mode,first):
        if mode not in MODES or first not in PHASE:
            raise ValueError("unexpected mode or phase")
        self.mode=mode
        self.first=first
        self.held=np.zeros(2,dtype=np.float32)
        self.old=self.held.copy()
        self.output=self.held.copy()
        self.tick=0

    def __call__(self,tick,cmd):
        if tick!=self.tick or self.tick>=servo.sim.STEPS:
            raise ValueError("discontinuous replay")
        self.tick+=1
        if tick>=self.first and (tick-self.first)%2==0:
            for axis,u in enumerate(self.held):
                x=0 if self.mode=="zero" and self.old[axis]*u<0 else u
                self.output[axis]=x if self.mode=="sample" else smooth(self.output[axis],x)
            self.old[:]=self.held
        self.held[:]=cmd
        return self.output


def name(method,mode,first):
    return f"{method}_{mode}_{first*5}ms"


def compare():
    if version("ruckig")!="0.12.2":
        raise ValueError("unexpected profile library")
    prev=(servo.ROOT/"return_study.json").read_bytes()
    old=json.loads(prev)
    m=servo.sim.field()
    rows,stats={},{}
    for method,acceleration in SPECS:
        # Reference checks also cover the unchanged push-to-reverse condition.
        if next(servo.cases(m,method,.65))!=old["cases"][method][0]:
            raise ValueError("changed reference")
        for mode,first in product(MODES,PHASE):
            key=name(method,mode,first)
            batch=list(servo.cases(m,method,.65,plant=lambda:Target(mode,first),max_accel=acceleration))
            rows[key]=batch
            s=stats[key]=servo.aggregate(batch)
            print(key,[(a,s[a]["completed"],s[a]["median_ms"]) for a in ("fixed","release")],
                  "advantage",s["median_saved_ms_at_150"],flush=True)
    return dict(scope="nominal 100 mm, open single disc, ideal state, no hardware",
                old_sha256=sha256(prev).hexdigest(),profile_limit=dict(SPECS),mujoco=version("mujoco"),
                ruckig=version("ruckig"),summary=stats,cases=rows)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    if opt.out.exists():
        raise FileExistsError(opt.out)
    results=compare()
    with opt.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(results,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
