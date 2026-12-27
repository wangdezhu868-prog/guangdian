"""Offline consistency checks of synthetic timing evidence, no detector or camera required."""
import json
from pathlib import Path

ROOT = Path(__file__).parent / "results/gold_clock"


def test_recorded_skew_demo():
    regular, default = json.loads((ROOT/"legacy.json").read_text("utf8"))
    control, timed = json.loads((ROOT/"enabled.json").read_text("utf8"))
    assert len({r["session_sha256"] for r in (regular,default,control,timed)})==1
    assert all(r["source"]=="synthetic" and r["sent_frames"]==0 and
               r["heartbeat"]["transmitted"]==0 for r in (regular,default,control,timed))
    assert regular["fixes"]==control["fixes"]==10
    assert default["fixes"]==0 and default["rejected"]["gold_unsynced"]==10
    used = [row["gold_clock"]["used_s"] for row in timed["rows"]
            if row["gold_clock"] and row["gold_clock"]["used_s"] is not None]
    assert sorted(set(used))==used and len(used)==timed["fixes"]==10


def test_recorded_stages():
    runs = json.loads((ROOT/"probe.json").read_text("utf8"))
    stats = json.loads((ROOT/"evaluation.json").read_text("utf8"))
    assert len(runs)==len(stats)==2
    for run,summary in zip(runs,stats):
        assert run["run_id"]==summary["run_id"] and run["source"]=="synthetic"
        assert run["shadow_only"] and run["sent_frames"]==0
        rows = [r for r in run["rows"] if r["observation"] is not None]
        assert len(rows)==summary["observations"]==13
        wait,total=[],[]
        for row in rows:
            o=row["observation"]
            start=min(o["exposure_ns"].values())
            assert start<=max(o["exposure_ns"].values())<=o["begin_ns"]<=o["ready_ns"]<=row["tick_ns"]<=row["done_ns"]
            wait.append((row["tick_ns"]-o["ready_ns"])/1e6)
            total.append((row["done_ns"]-start)/1e6)
        for k,values in (("capture_to_done",total),("ready_to_tick",wait)):
            assert max(values)==summary["stages_ms"][k]["maximum"]
        assert sum(t>=150 for t in wait)==summary["ready_wait_ge150"]
        assert sum(t>=150 for t in total)==summary["age_ge150"]
