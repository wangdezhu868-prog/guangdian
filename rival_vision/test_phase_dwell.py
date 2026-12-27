"""Neutral hold checks on valid, cancelled and queued commands."""
from copy import deepcopy

import numpy as np
import pytest

from . import phase_dwell as d
from .test_phase_wire import BODY, packet

V = d.wire.VECTOR


def test_request_during_hold_never_reappears_if_following_slot_is_stopped():
    trace = [packet(0,200,80),packet(50,-220,80),packet(55,-220,80),
             dict(packet(65,0),status="inhibited"),packet(100,0)]
    saved = deepcopy(trace)
    result = d.neutral(trace)
    assert trace==saved and [x[V] for x in result]==[
        [200,80,0],[0,80,0],[0,80,0],[0,0,0],[0,0,0]]
    for a,b in zip(trace,result,strict=True):
        assert {k:v for k,v in a.items() if k!=V}=={k:v for k,v in b.items() if k!=V}


@pytest.mark.parametrize("gap,expected",[(5,0),(9,0),(10,-298),(20,-298)])
def test_one_mcu_tick_measured_at_receiver(gap,expected):
    trace = [packet(0,298),packet(40,-298),packet(40+gap,-298)]
    out = d.neutral(trace)
    assert out[-1][V][0]==expected
    for phase in range(10):
        plan = d.hb.schedule(out,0,100*d.MS,phase*d.MS)
        samples = d.hb.targets(out,plan)[0][:,0]
        assert np.any((samples==0)&(np.arange(len(samples))>=4))
        assert not np.any(samples[:-1]*samples[1:]<0)


def test_queued_transmission_can_shorten_an_apparent_10_ms_hold():
    # Previous positive packet is already in flight as the zero queues.
    trace = [packet(0,298),packet(39,298),dict(packet(40,298),slot_ns=40*d.MS-1,
              origin=39*d.MS),packet(40,-298),packet(50,-298),packet(80,-298)]
    assert [r[V][0] for r in d.neutral(trace)]==[298,298,298,0,0,-298]


def test_rejects_unguarded_motion_and_short_delay():
    with pytest.raises(ValueError,match="inhibited"):
        d.neutral([dict(packet(1,200),status="old_feedback")])
    with pytest.raises(ValueError,match="sampling"):
        d.neutral([packet(1,200)],hold=d.hb.TICK-1)


def test_every_sampled_direction_change_has_a_zero_even_with_jitter_and_gaps():
    codes,labels,lookup = d.compile_dwell(BODY)
    assert len(labels)==400
    table = np.pad(lookup,((1,0),(0,0)))
    for row in codes:
        values = table[row[row!=d.wire.HOLD]]
        assert not np.any(values[1:]*values[:-1]<0)


@pytest.mark.parametrize("clock",["nominal","dispatch"])
@pytest.mark.parametrize("arm",["continue","return"])
def test_neutral_replays_existing_host_loop_when_the_next_slot_is_late_enough(monkeypatch,clock,arm):
    from . import phase_run as run
    k = (8130000,415,arm,"watch","fixed")
    name = run.title(k,clock,"host")
    z = run.runs.unpack(run.ROOT/"matches"/(name+".json.gz"))
    transform = d.wire.transform
    def replay(rows,mode):
        return d.neutral(rows) if mode=="host" else transform(rows,mode)
    monkeypatch.setattr(d.wire,"transform",replay)
    with run.e.path_context(k):
        out = run.score.measure(z,pixels=False)
    assert out["clear"] and out["reversal"]["reverse_ms"]==(85 if clock=="nominal" else 175)
