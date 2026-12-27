"""Extract to an empty directory and run python -I check.py."""
import json
import sys
from pathlib import Path
import numpy as np

if __name__=="__main__" and __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g9_live import BASE,FourFace,OUTCOMES,STEPS
from strategy_v2.g9_watch import Observer


def run():
    fixture=json.loads((BASE/"fixture.json").read_text(encoding="utf8"))
    model=FourFace()
    for trial in fixture:
        for row,t in zip(trial["events"],STEPS[:6],strict=True):
            expected=row["expected"]
            item=model.estimate(**row["args"])
            assert row["args"]["t"]==t
            for k in OUTCOMES:
                np.testing.assert_allclose(item["estimates"][k],expected["estimates"][k],atol=2.e-6,rtol=0.)
            assert item.get("advice")==expected.get("advice")
            if t>24:
                continue
            for name,v in item["actions"].items():
                ref=expected["actions"][name]
                assert v["available"]==ref["available"]
                np.testing.assert_allclose(v["gain"],ref["gain"],atol=2.e-6,rtol=0.)
                for k,a in v["opponent_600ms"].items():
                    np.testing.assert_allclose(a,ref["opponent_600ms"][k],atol=2.e-6,rtol=0.)
    print("G9 CPU verified",len(fixture),"traces, 6 moments, NumPy",np.__version__)
    print(json.dumps(model.estimate(**fixture[0]["events"][0]["args"]),indent=2))


if __name__=="__main__":
    run()
