"""Cumulative first-goal incidence on complete pairs, including failures to score."""
import argparse
import json
from pathlib import Path

import numpy as np

from strategy_v2.g3_report import unpack

OUT=Path(__file__).parent/"results"/"g3"


def curve(folder):
    def load(name):
        return json.loads((folder/(name+".json")).read_text(encoding="utf8"))
    meta=load("manifest")
    arms=meta["arms"]
    shape=(len(arms),len(meta["sensors"]),len(meta["opponents"]),meta["layouts"],2)
    raw=[unpack(load(tag),shape) for tag in ("standard","dr")]
    output={}
    for s,mode in enumerate(meta["sensors"]):
        keep=np.stack([row[0][s] for row in raw])
        output[mode]={}
        for a,name in enumerate(arms):
            points=np.stack([row[1][a,s] for row in raw])[keep]
            times=np.stack([row[3][a,s] for row in raw])[keep]
            output[mode][name]={"n":int(points.size),"curve":[]}
            for sec in (4,5,6,7,8,10,12,20,30,60):
                by=(times>0.)&(times<=sec+1.e-6)
                w=int(((points==1.)&by).sum())
                l=int(((points==0.)&by).sum())
                output[mode][name]["curve"].append(dict(t=sec,won=w,lost=l,unresolved=points.size-w-l))
            print(mode,name,[(row["t"],row["won"],row["lost"]) for row in output[mode][name]["curve"] if row["t"] in (5,6,8,60)])
    (folder/"finish_curve.json").write_text(json.dumps(output,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=["test","race"])
    curve(OUT/p.parse_args().tag)
