import json
from pathlib import Path

import numpy as np
import pytest

from . import phase_own as own


def test_duplicate_indices_and_timing():
    hold = own.wire.HOLD
    lookup = np.array([[1,2],[1,2],[0,0]])
    a = np.array([[hold,1,3],[hold,2,0]])
    b = np.array([[hold,2,0],[hold,3,0]])
    assert own.changed(a,b,lookup).tolist() == [False,True]
    b[0,0] = 0
    with pytest.raises(ValueError,match="MCU clocks"):
        own.changed(a,b,lookup)


def test_frozen_host_archive():
    root = own.run.ROOT
    report = json.loads(own.OUT.read_bytes())
    old = json.loads((root/"stress.json").read_bytes())
    assert report["source"] == own.digest(root/"stress.json")
    assert report["score"] == own.digest(root/"score.json") == old["source"]
    assert report["script"] == own.digest(Path(own.__file__))
    assert report["delay"] == own.digest(Path(own.delay.__file__))
    assert report["dwell"] == own.digest(Path(own.dwell.__file__))
    assert report["request_source"] == "host" and report["sent_frames"] == 0
    assert report["trajectories"] == 12800
    assert report["cpu_checks"] == sum(r["checks"] for r in report["table"].values())
    seen = set()
    for k,source,mode,body,ref in own.base.programs(root):
        if source != "host" or mode != "host":
            continue
        key = own.base.runs.key(k)
        seen.add(key)
        r = report["table"][key]
        assert r["request_mm_s"] == body.tolist() and r["end_ms"] == ref["end_ms"]
        own.verify_host(r, old["table"][key]["host"]["host"])
        assert sum(r["sampled_zeros"].values()) == sum(r["host_zeros"].values()) == 400
        assert r["modified_clocks"] == len({x["index"] for x in r["changed"]})
        assert r["checks"] == 8*len(set(r["checked_clocks"]))
        assert r["changed_margin"] <= 4*r["modified_clocks"]
        for metric in ("buffer","overlap"):
            row = r["all"][metric]
            assert row["n"] == 1600
            assert row["dwell"] == row["host"]+row["added"]-row["prevented"]
            for group in ("clock","grip"):
                for field,total in row.items():
                    assert total == sum(g[metric][field] for g in r[group].values())
    assert seen == set(report["table"]) and len(seen) == 4
    row = report["table"]["8240006_415_return_watch_fixed"]
    assert row["all"]["buffer"]["host"] == 1292
    assert row["all"]["overlap"]["host"] == 180
