"""Run in a new folder with python -I check.py. NumPy only."""
import json
from pathlib import Path
import sys
import numpy as np
if __name__=="__main__" and __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g10_watch import Hybrid,OUT,TIMES


def equal(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:
            equal(a[key],b[key])
    elif type(a) is float:
        np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-6)
    else:
        assert a==b


def run():
    data=json.loads((OUT/"fixtures.json").read_text("utf8"))
    obs=Hybrid(with_lane=True)
    for case in data:
        obs.reset()
        for t,item in zip(TIMES,case["items"],strict=True):
            out=obs.step(t,item["visual"],case["side"],item["bits"],item["tracks"])
            if item["expected"] is not None:
                equal(item["expected"],out)
    print("G10 NumPy verified",len(data),"traces",len(TIMES),"ticks each")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    run()
