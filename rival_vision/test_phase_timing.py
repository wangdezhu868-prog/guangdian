"""Timing-only tests, independent of camera packages and model files."""
from copy import deepcopy

import pytest

from . import phase_timing as observer

MS = observer.MS


def simple(ready=145,side=152,tick=150):
    ns = lambda x:x*MS
    clock = dict(front=ns(60),rear=ns(60))
    meta = dict(exposure_ns=clock,begin_ns=ns(70),ready_ns=ns(ready))
    event = dict(paired=True,sensor_ns=ns(60),begin_ns=ns(ready),done_ns=ns(side))
    use = dict(exposure_ns=clock,ready_ns=ns(ready),delivered_ns=ns(tick))
    return dict(source="synthetic",start_ns=0,phase_ms=0,sent_frames=0,shadow_only=True,
                edge_shadow=dict(events=[event]),
                rows=[dict(tick_ns=ns(tick),observation=meta,policy_use=dict(camera=use))])


def test_never_matches_intermediate_or_reuses_old_exposure():
    info = simple()
    events = info["edge_shadow"]["events"]
    events.append(dict(events[0],paired=False,done_ns=150*MS))
    out = observer.analyze(info)
    assert out["actual"]=={"late_side":1} and out["samples"][0]["side_slack_ms"]==-2
    assert out["candidate"]==dict(phase_ms=31,usable=1,superseded=0,median_slack_ms=29.)
    events.pop(0)
    assert observer.analyze(info)["candidate"] is None
    assert observer.analyze(info)["actual"]=={"missing_side":1}


def test_matching_at_deadline_and_stale_or_late_use():
    assert observer.analyze(simple(side=150))["actual"]=={"usable":1}
    assert observer.analyze(simple(side=150))["fixed"]["usable"]==0
    info = simple()
    row = info["rows"][0]
    use = row.pop("policy_use")
    assert observer.analyze(info)["actual"]=={"unused":1}
    info["rows"].append(dict(tick_ns=300*MS,observation=None,policy_use=use))
    assert observer.analyze(info)["actual"]=={"old":1}
    info["rows"].append(deepcopy(info["rows"][-1]))
    with pytest.raises(ValueError,match="exposure mismatch"):
        observer.analyze(info)


def test_one_latest_slot_and_clock_validation():
    records,_ = observer.timings(simple())
    another = dict(records[0],ready=149*MS,done=150*MS)
    assert observer.projection([*records,another],0,0,0)==dict(
        phase_ms=0,usable=1,superseded=1,median_slack_ms=0.)
    with pytest.raises(ValueError):
        observer.analyze(simple(ready=164))
    with pytest.raises(ValueError):
        observer.analyze(simple(side=135))


def test_diagnostic_does_not_predict_after_shutdown():
    info = simple(side=150)
    info["rows"].append(dict(tick_ns=152*MS,reason="end",observation=None))
    assert observer.analyze(info)["candidate"] is None


def test_clock_at_recorded_cutoff():
    info = simple()
    info["rows"].append(dict(tick_ns=190*MS,reason="end",observation=None))
    assert observer.analyze(info)["candidate"]["phase_ms"]==31
