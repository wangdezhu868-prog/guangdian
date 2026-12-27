"""Host write audit, including the legacy recorder with no policy events."""
import json

import pytest

from hardware_v3.electronics.chassis_link import tx,ZERO
from .log import Recorder
from .dispatch import MS,audit


def test_repeat_age_is_not_a_delay(tmp_path):
    path=tmp_path/"body.jsonl"
    with Recorder(path,"demo",source="synthetic") as r:
        r.segment(10*MS,500*MS)
        r.camera(7,0,1*MS,3*MS)
        r.policy(10*MS,14*MS,frame_seq=7)
        for when in range(20,180,40):
            r.tx(when*MS,tx(.2,0.,0.),10*MS,frame_seq=7)
        r.policy(160*MS,161*MS)
        r.policy(310*MS,314*MS)
        r.tx(320*MS,ZERO,310*MS,brake=True)
        r.policy(460*MS,470*MS)
    data=audit(path)
    assert data["writes"]==5 and data["repeats"]==3
    assert data["decisions_written"]==2 and data["no_write_before_newer"]==1
    assert data["unresolved_at_end"]==1 and data["gaps_ge120"]==1
    assert data["all_write_age_ms"]["maximum"]==130.
    assert data["first_write_age_ms"]["maximum"]==10.
    assert data["first_after_ready_ms"]["maximum"]==6.
    assert data["exposure_to_first_ms"]["p50"]==20.


def test_nonzero_late_and_earlier_decision(tmp_path):
    path=tmp_path/"body.jsonl"
    with Recorder(path,"legacy",source="synthetic") as r:
        r.segment(10*MS,500*MS)
        r.tx(20*MS,tx(.2,0.,0.),2*MS)
        r.tx(200*MS,tx(.2,0.,0.),150*MS)
        r.tx(300*MS,tx(.2,0.,0.),80*MS)
    d=audit(path)
    assert d["prior_origins"]==1 and d["first_write_age_ge150"]==1
    assert d["nonzero_reverted_origin"]==d["nonzero_age_ge220_at_write_return"]==1
    assert d["first_after_ready_ms"] is None and d["no_write_before_newer"] is None


def test_ready_check(tmp_path):
    path=tmp_path/"body.jsonl"
    with Recorder(path,"bad",source="synthetic") as r:
        r.segment(0,500*MS)
        r.policy(10*MS,24*MS)
        r.tx(20*MS,tx(.2,0.,0.),10*MS)
    with pytest.raises(ValueError,match="predates"):
        audit(path)
    lines=path.read_text().splitlines()
    lines[2]=json.dumps(dict(json.loads(lines[2]),ready_ns=11*MS))
    lines[3]=json.dumps(dict(json.loads(lines[3]),brake=True))
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError,match="full zero"):
        audit(path)
