"""Measured observer timestamps, matching, and bounded error propagation."""
from threading import Event
from types import SimpleNamespace

import pytest

from . import test_front_shadow as fixture
from .phase_observer import PhaseShadow

rig = fixture.rig
MS = fixture.MS


def test_side_worker_accepts_primary_without_driving_or_manual_poll(monkeypatch,rig):
    measured = Event()
    model = SimpleNamespace(cut=.4,digest="fake",detect=lambda im:None)
    monkeypatch.setattr(fixture,"FrontShadow",lambda *a,**kw:PhaseShadow(*a,visible=model,**kw))
    feed = fixture.Feed(rig)
    live = feed.live
    consume = live.side_step
    def tap():
        result = consume()
        if result:
            measured.set()
        return result
    monkeypatch.setattr(live,"side_step",tap)
    feed.pair(50)
    with live.workers():
        assert measured.wait(8)
    result = live.finish()
    assert result["sent_frames"]==0 and result["edge_shadow"]["counts"]["measured"]==1
    assert result["phase_audit"]["no_delivery"]==1
    assert result["rows"][-1]["reason"]=="end"


def test_worker_failure_propagates_and_all_workers_stop(monkeypatch,rig):
    model = SimpleNamespace(cut=.4,digest="fake",detect=lambda im:None)
    live = PhaseShadow(*rig,team="red",golden=True,visible=model,synthetic_clock=lambda:MS)
    started = Event()
    def fail():
        started.set()
        raise RuntimeError("side worker failed")
    monkeypatch.setattr(live,"side_step",fail)
    with pytest.raises(RuntimeError,match="side worker failed"):
        with live.workers():
            live._wake_side.set()
            assert started.wait(5)
    assert live.closed and live.rows[-1]["action"]=="stop"
