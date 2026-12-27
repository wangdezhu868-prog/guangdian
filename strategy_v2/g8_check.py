"""Extract into a clean directory; run python -I check.py."""
import json
import sys
from pathlib import Path
import numpy as np

if __name__=="__main__" and __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g8_live import BASE,GoldReadout,STEPS
from strategy_v2.g8_watch import Observer


def run():
    fixture=json.loads((BASE/"fixture.json").read_text(encoding="utf8"))
    model=GoldReadout()
    observer=Observer()
    for item in fixture:
        for j,t in enumerate(STEPS):
            row=model.predict(t,item["frames"][j:j+3],item["state"] if t==20 else None)
            np.testing.assert_allclose(list(row["contact"].values()),item["contact"][j],rtol=0.,atol=2.e-6)
            np.testing.assert_allclose(row["ppo_terminal_win"],item["p"][j],rtol=0.,atol=2.e-6)
            if t==20:
                assert row["advice"]==item["choice"]
                np.testing.assert_allclose(row["estimated_win_difference"],item["delta"],rtol=0.,atol=2.e-6)
                np.testing.assert_allclose(list(row["opponent"]["3.60"]["response"].values()),item["response"],rtol=0.,atol=2.e-6)
            else:
                assert "advice" not in row
    print("G8 CPU verified",len(fixture),"traces",len(STEPS),"moments, NumPy",np.__version__)
    print(json.dumps(model.predict(20,fixture[0]["frames"][:3],fixture[0]["state"]),indent=2))


if __name__=="__main__":
    run()
