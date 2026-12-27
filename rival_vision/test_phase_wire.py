"""Serial timing regressions against the ordinary heartbeat and MCU replay."""
from copy import deepcopy

import numpy as np
import pytest

from . import phase_wire as w


BODY = np.array([[0, 0], [298, 0], [-298, 0], [-140, 60], [120, -30], [120, 70],
                 [-120, -70], [0, 100], [0, -100], [100, 230], [120, -91], [0, 0],
                 [-200, 0]], dtype=np.int16)


def packet(ms, x, y=0, z=0):
    return dict(slot_ns=ms * w.MS, origin=ms * w.MS, status="ok", periodic=True,
                body_mm_s_mrad_s=[x, y, z])


def test_axis_reset_is_based_on_previous_unmodified_heartbeat():
    trace = [packet(0, 298, 40, 15), packet(40, -298, 40, 15),
             packet(80, 298, -40, 15), packet(120, 298, -40, 15)]
    before = deepcopy(trace)
    for mode in ("stock", "mcu"):
        out = w.transform(trace, mode)
        assert out == trace
        out[0][w.VECTOR][0] = 0
        assert trace == before
    host = w.transform(trace, "host")
    assert [s[w.VECTOR] for s in host] == [[298, 40, 15], [0, 40, 15], [0, 0, 15], [298, -40, 15]]
    burst = w.transform(trace, "burst")
    assert len(burst) == 6
    assert burst[1] == host[1]
    assert burst[2] == dict(trace[1], slot_ns=40 * w.MS + 1, periodic=False)
    assert trace == before


def test_inhibited_zero_is_not_a_pending_reversal():
    outage = dict(packet(40, 0), status="old_feedback")
    trace = [packet(0, 298), outage, packet(80, -298)]
    for mode in w.MODES:
        assert w.transform(trace, mode) == trace
    with pytest.raises(ValueError, match="inhibited"):
        w.transform([packet(0, 298), dict(packet(40, -298), status="old_feedback")], "host")
    with pytest.raises(ValueError, match="conflict"):
        w.transform([packet(0, 298), packet(40, -298), dict(packet(40, -298), slot_ns=40*w.MS+1)],
                    "burst")


def physical(values, lookup):
    assert values.dtype == lookup.dtype == np.int32
    assert values.shape == (400, 390) and lookup.shape == (39, 2)
    assert values.flags.c_contiguous and lookup.flags.c_contiguous
    updates = values != w.HOLD
    assert np.all((values[updates] >= 0) & (values[updates] <= len(lookup)))
    raw = np.full((*values.shape, 2), w.HOLD, np.int32)
    raw[updates] = np.pad(lookup, ((1, 0), (0, 0)))[values[updates]]
    assert not np.any((values > 0) & updates & (raw == 0).all(axis=2))
    return raw


def test_300ms_burst_can_be_missed_or_sampled():
    samples = {}
    for mode in w.MODES:
        codes, _, lookup = w.sweep(BODY, mode)
        samples[mode] = physical(codes, lookup)[:, :, 0]
    # 300,310,320,330 ms with the first heartbeat and MCU both at t=0.
    assert samples["stock"][0, 60:67:2].tolist() == [298, -298, -298, -298]
    assert samples["mcu"][0, 60:67:2].tolist() == [298, 0, -298, -298]
    assert samples["host"][0, 60:67:2].tolist() == [298, 0, 0, -298]
    assert samples["burst"][0, 60:67:2].tolist() == [298, -298, -298, -298]
    # At 301 ms only the first frame has arrived. It affects the 305 ms substep.
    assert samples["burst"][1, 60:64].tolist() == [w.HOLD, 0, w.HOLD, -298]


def test_all_clock_rows_match_legacy_and_selected_rows_match_independent_fifo():
    from strategy_v2 import mini_pulse
    from . import edge_flip, probe_dynamics

    original = BODY.copy()
    signed, order = probe_dynamics.clocks()
    for mode in w.MODES:
        codes, labels, lookup = w.sweep(BODY, mode)
        values = physical(codes, lookup)
        np.testing.assert_array_equal(labels, order)
        np.testing.assert_array_equal(codes == w.HOLD, signed == mini_pulse.HOLD)
        if mode == "stock":
            active = signed != w.HOLD
            expected = np.pad(BODY, ((1, 0), (0, 0)))[signed[active].clip(min=0)]
            np.testing.assert_array_equal(values[active], expected)
        for row in (0, 1, 79, 83, 118, 167, 200, 249, 313, 320, 366, 399):
            times, sources = w._slots(row, labels[row], mini_pulse)
            trace = []
            for t, source in zip(times, sources, strict=True):
                s = int(source)
                body = BODY[s-1].tolist() if s > 0 else [0, 0]
                trace.append(dict(slot_ns=int(t), origin=(abs(s)-1)*w.CONTROL if s else None,
                                  status="ok" if s > 0 else "blocked", body_mm_s_mrad_s=body+[0]))
            events = w.transform(trace, mode)
            table = w.hb.schedule(events, 0, w.END, row % 10 * w.MS)
            wire, _ = w.hb.targets(events, table)
            if mode == "mcu":
                wire = edge_flip.cleared(wire)
            keep = table[:, 1] < w.STEPS
            np.testing.assert_array_equal(values[row, table[keep, 1]], wire[keep, :2])
    np.testing.assert_array_equal(BODY, original)


def test_bad_body_or_mode_is_rejected():
    for bad in (BODY[:-1], BODY.astype(float), np.full_like(BODY, 400),
                np.full(BODY.shape, 2**32 + 1, dtype=np.uint64)):
        with pytest.raises(ValueError):
            w.sweep(bad, "stock")
    with pytest.raises(ValueError):
        w.sweep(BODY, "unknown")
