"""Pure replay checks on the archived 2x2 gold timing comparison and live probe."""
from hashlib import sha256
from pathlib import Path
import json
import pytest

from .route_evidence import audit


ROOT=Path(__file__).parent/"results"/"consumption"


def records(name):
    path=ROOT/f"route_{name}.json"
    raw=path.read_bytes()
    runs=json.loads(raw.decode("utf-8-sig"))
    data=json.loads(path.with_name(path.stem+"_audit.json").read_text(encoding="utf8"))
    assert data["input_sha256"]==sha256(raw).hexdigest()
    assert data["runs"]==[audit(r,probe=name=="probe") for r in runs]
    assert all(r["sent_frames"]==0 for r in runs)
    return runs[1],data["runs"][1]


@pytest.mark.parametrize("lo,hi,lead",[("sync","clock",0),("stock","replay",20)])
def test_fixed_clock_pairs(lo,hi,lead):
    a,x=records(lo)
    b,y=records(hi)
    assert a["session_sha256"]==b["session_sha256"] and a["golden"] and b["golden"]
    assert not a["timed_gold"] and b["timed_gold"]
    for left,right in zip(a["rows"],b["rows"],strict=True):
        for key in ("decision_ns","camera_ns","pose_ns","ready_ns","preview_ns",
                    "request_m_s","action","preview_frame_hex","preview_gate","pieces"):
            assert left[key]==right[key]
    assert (x["used"],y["used"])==((10 if lead==0 else 0),10)
    assert x["counts"]["cached_seen"]==(0 if lead else 2)
    assert y["counts"]["cached_seen"]==0
    assert x["counts"]["local_detours"]==y["counts"]["local_detours"]==0
    gaps=[v for v in y["calls"] if v["visual_evidence"]=="no_new_pair"]
    assert [v["fix_age_ms"] for v in gaps]==[250+lead,400+lead,550+lead]
    for v in y["calls"]:
        if v["fix_age_ms"] is not None:
            assert abs(v["fix_age_ms"]-v["model_age_ms"])<.001
    if not lead:
        old=[v["model_age_ms"] for v in x["calls"] if v["visual_evidence"]=="no_new_pair"]
        assert old==pytest.approx([0.,0.,150.],abs=.001)


def test_paced_fixture_only():
    _,report=records("probe")
    cached=[v for v in report["calls"] if v["cached_seen"]]
    assert len(cached)==2
    assert all(v["fix_age_ms"]>300 and v["model_age_ms"]==0 for v in cached)
