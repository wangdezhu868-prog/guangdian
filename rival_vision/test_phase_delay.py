import json
import numpy as np
import pytest

from . import phase_delay as delay,phase_holdout as held


def test_added_and_prevented_are_separate():
    a = np.array([[-34.,1.,0.,2.]])
    b = np.array([[1.,-35.,0.,2.]])
    r = delay.summarize(a,b,np.array(["zero"]))
    assert r["all"]["overlap"]==dict(n=4,host=1,dwell=1,added=1,prevented=1)
    assert r["all"]["buffer"]==dict(n=4,host=2,dwell=2,added=1,prevented=1)
    assert r["clock"]["zero"]==r["all"]


def test_invalid_margins():
    with pytest.raises(ValueError):
        delay.summarize(np.zeros((1,4)),np.full((1,4),np.nan),np.array(["zero"]))


def test_recheck_plan_and_observation_windows():
    report = held.study()
    assert report==json.loads(held.OUT.read_bytes())
    assert len(report["rows"])==200
    assert all(not z["cues"] for z in report["rows"].values() if z["arm"]=="absent")


def test_gpu_archive_and_pairing():
    root = delay.run.ROOT
    base = json.loads((root/"stress.json").read_bytes())
    assert base["source"]==held.lane_scan.digest(root/"score.json")
    assert base["trajectories"]==44800
    data = json.loads((root/"delay.json").read_bytes())
    assert data["source"]==held.lane_scan.digest(root/"stress.json")
    assert data["script"]==held.lane_scan.digest(delay.__file__)
    assert data["trajectories"]==12800
    assert data["cpu_checks"]==sum(v["checks"] for v in data["table"].values())
    for key,r in data["table"].items():
        assert sum(r["sampled_zeros"].values())==400
        assert r["modified_clocks"]==len({x["index"] for x in r["changed"]})
        assert r["all"]["buffer"]["host"]==base["table"][key]["stock"]["host"]["guard"]
        for metric in ("buffer","overlap"):
            counts = r["all"][metric]
            assert counts["n"]==1600
            assert counts["dwell"]==counts["host"]+counts["added"]-counts["prevented"]
            for f,y in counts.items():
                for group in ("grip","clock"):
                    assert sum(v[metric][f] for v in r[group].values())==y
