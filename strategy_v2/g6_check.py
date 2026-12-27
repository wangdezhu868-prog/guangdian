"""Standalone test after extraction: python -I check.py"""
import json
import sys
from pathlib import Path
import numpy as np

if __name__=="__main__" and __package__ in ("",None):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g6_live import PATH,GoldTimeline,inference
from strategy_v2.g6_route import recommendation


def check():
    ref=json.loads(PATH.with_name("fixture.json").read_text(encoding="utf8"))
    watch=GoldTimeline()
    x=np.asarray(ref["frames"],np.float32)
    assert x.shape==(2,4,20)
    y=inference(x,watch.weights)
    np.testing.assert_allclose(y,ref["expected"],atol=2.e-6,rtol=0.)
    ask,margin=recommendation(x[:,0],watch.weights)
    np.testing.assert_array_equal(ask,[True,False])
    for j in range(4):
        for i in range(2):
            r=watch.predict(x[i,:j+1])
            assert r["time_s"]==[3.90,5.10,6.,7.95][j]
            np.testing.assert_allclose(list(r["final"].values()),y[i,j,:3],atol=2.e-6,rtol=0.)
            assert ("next" in r)==(j<3)
            if j==0 and "experimental_if_direct" in r:
                np.testing.assert_allclose(margin[i],r["experimental_if_direct"]["predicted_win_difference"],atol=2.e-6)
    print("G6 CPU OK",np.__version__,"8 observed prefixes, 2 choices, optional bench disabled")
    print(json.dumps(watch.predict(x[0,:2]),indent=2))


if __name__=="__main__":
    check()
