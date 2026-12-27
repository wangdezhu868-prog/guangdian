"""Run in a new folder with python -I check.py. NumPy only."""
import json
from pathlib import Path
import sys
import numpy as np
if __name__=="__main__" and __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g11_policy import Driver,OUT


def equal(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:
            equal(a[key],b[key])
    elif type(a) is float or isinstance(a,list):
        np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-6)
    else:
        assert a==b


def run():
    data=json.loads((OUT/"fixtures.json").read_text("utf8"))
    obs=Driver()
    for case in data:
        obs.reset()
        for item in case["items"]:
            out=obs.observe(**item["inputs"])
            equal(item["expected"],out)
    print("G11 NumPy verified",len(data),"traces")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    run()
