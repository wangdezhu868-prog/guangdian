"""Run python -I check.py from the extracted archive."""
from pathlib import Path
import json
import sys
import numpy as np
if __name__=="__main__" and __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from strategy_v2.g7_watch import Observer
from strategy_v2.g7_live import BASE


def run():
    expected=json.loads((BASE/"fixture.json").read_text(encoding="utf8"))
    watcher=Observer()
    for item in expected:
        history=item["frames"]
        result=watcher.model.predict(history)
        skill=watcher.skill.predict(history)
        assert result["research_choice"]==item["choice"]
        np.testing.assert_allclose(list(skill["current_skill"].values()),item["now"],atol=2.e-6,rtol=0.)
        for name in ("escape","relane"):
            np.testing.assert_allclose(list(result["by_action"][name]["5.70"]["vs_ppo"].values()),
                                       item[name],atol=2.e-6,rtol=0.)
            np.testing.assert_allclose(list(skill["future"][name]["5.70"]["comparison"].values()),
                                       item["skill_"+name],atol=2.e-6,rtol=0.)
    print("G7 NumPy verified",len(expected),"fixtures",np.__version__)
    print("Example current skill probabilities",skill["current_skill"])


if __name__=="__main__":
    run()
