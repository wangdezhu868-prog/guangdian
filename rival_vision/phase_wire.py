"""Offline WHEELTEC reversal timing. No serial sender or vehicle interface.

Body axes are forward and left in integer mm/s. Host policies affect packets
before sampling. The hypothetical MCU policy affects sampled targets only.
"""
from copy import deepcopy
from functools import lru_cache

import numpy as np

from hardware_v3.electronics.delivery import CONTROL, MS, STEP, opportunities
from hardware_v3.stop.log import check, stamp
from strategy_v2 import mini_heartbeat as hb


MODES = ("stock", "mcu", "host", "burst")
N = 13
END = N * CONTROL
STEPS = END // STEP
HOLD = 10000
VECTOR = "body_mm_s_mrad_s"


def transform(trace, mode):
    """Copy a gated trace for mini_heartbeat.schedule, retaining its timestamps.

    For burst, +1 ns indicates queue order only. Each frame still occupies a
    full UART slot. Never move a later heartbeat to make space for the pair.
    For mcu, apply edge_flip.cleared to hb.targets(...)[0] AFTER sampling.
    """
    check(mode in MODES, "unknown wire mode")
    rows = deepcopy(list(trace))
    if mode in ("stock", "mcu"):
        return rows
    previous = (0, 0)
    result = []
    for i, row in enumerate(rows):
        t = stamp(row["slot_ns"])
        v = row[VECTOR]
        check(len(v) == 3 and all(type(x) is int for x in v)
              and abs(v[2]) <= 250 and 1000 * (abs(v[0]) + abs(v[1])) + 178 * abs(v[2]) <= 650000,
              "invalid body vector")
        check(not any(v) or (row["status"] == "ok" and row["origin"] is not None
                             and 0 <= t - stamp(row["origin"]) < 220 * MS),
              "inhibited or stale raw motion")
        change = [a * b < 0 for a, b in zip(previous, v[:2], strict=True)]
        previous = tuple(v[:2])  # Compare original packets, including inhibited zeros.
        if any(change):
            row[VECTOR] = [0 if change[j] else v[j] for j in range(2)] + [v[2]]
            if mode == "burst":
                check(i + 1 == len(rows) or t + 1 < stamp(rows[i + 1]["slot_ns"]),
                      "burst conflicts with next slot")
                check(t + 1 - row["origin"] < 220 * MS, "burst expires before second frame")
                result.append(row)
                row = dict(row, slot_ns=t + 1)
                row[VECTOR] = list(v)
                if "periodic" in row:
                    row["periodic"] = False
        result.append(row)
    return result


def _slots(index, label, pulse):
    """Reconstruct unsampled gate events from probe_dynamics.clocks' design.

    A host reversal depends on the prior *send* even when neither packet was
    sampled. The signed decision ids are checked against the original compiler.
    """
    label = str(label)
    beat = (index // 10 % 8) * 5 * MS
    costs = np.zeros(N, np.int64)
    if label == "jitter":
        costs = pulse.g.costs(78463000 + index)[:N] * 1000
    elif label in ("periodic", "late"):
        costs[2:] = 60 * MS
    decisions = np.arange(N, dtype=np.int64) * CONTROL
    ready = decisions + costs
    events = list(opportunities(0, END, ready.tolist(), offset=beat, on_ready=label != "periodic"))
    send, src = np.asarray(events, np.int64)[:, :2].T
    # Same 20 Hz pose and feedback as mini_pulse.compile_clock. No pose gaps
    # in this design, only the 350 and 400 ms feedback samples may be absent.
    pose = np.arange(0, END, 50 * MS, dtype=np.int64)
    feedback = pose[~np.isin(pose, [350 * MS, 400 * MS])] if label == "drop" else pose

    def expired(t):
        def age(series):
            return t - series[np.searchsorted(series, t, side="right") - 1]
        return (age(pose) >= 100 * MS) | (age(feedback) >= 120 * MS)

    stale = expired(ready)[src] | expired(send) | (send - decisions[src] >= 220 * MS)
    cancelled = np.maximum.accumulate(np.where(stale, src, -2)) == src
    return send, np.where(cancelled, -(src + 1), src + 1)


def _receive(send, first, sample, extra=None, original=None):
    """Vectorized FIFO equivalent of hb.schedule. Equality includes the frame."""
    # Time spent serializing packets strictly before each send. A second
    # packet at t+1 ns is always queued before the first packet can finish.
    prior = np.arange(send.shape[1], dtype=np.int64)[None, :] * hb.UART
    if extra is not None:
        prior = prior + (np.cumsum(extra, axis=1) - extra) * hb.UART
    finish = np.maximum.accumulate(send - prior, axis=1) + prior + hb.UART
    if extra is not None:
        # A non-burst slot is duplicated at the same completion time, with
        # the same code. It consumes no additional UART time.
        finish = np.stack((finish, finish + extra * hb.UART), axis=2).reshape(len(send), -1)
        first = np.stack((first, original), axis=2).reshape(len(send), -1)
    result = np.empty(sample.shape, np.int32)
    for j in range(len(send)):
        column = np.searchsorted(finish[j], sample[j], side="right")
        result[j] = np.r_[0, first[j]][column]
    return result


def _steps(values, sample):
    # Use the first 5 ms step starting on or after each MCU tick. The last
    # rounded tick can lie at the excluded right boundary of the 1950 ms run.
    steps = (sample + STEP - 1) // STEP
    result = np.full((len(sample), STEPS + 1), HOLD, dtype=np.int32)
    result[np.arange(len(sample))[:, None], steps] = values
    return np.ascontiguousarray(result[:, :STEPS])


@lru_cache(maxsize=1)
def _grid():
    from strategy_v2 import mini_pulse
    from . import probe_dynamics

    expected, labels = probe_dynamics.clocks()
    check(mini_pulse.HOLD == HOLD and expected.shape == (400, STEPS), "changed clock design")
    entries = [_slots(j, label, mini_pulse) for j, label in enumerate(labels)]
    width = max(len(t) for t, _ in entries)
    send = np.full((len(entries), width), END, np.int64)
    source = np.zeros_like(send, dtype=np.int32)
    for i, (t, src) in enumerate(entries):
        send[i, :len(t)] = t
        source[i, :len(t)] = src
        check(np.all(np.diff(t) > 1), "burst slot collision in grid")
    sample = (np.arange(0, END, hb.TICK, dtype=np.int64)[None, :]
              + (np.arange(len(entries), dtype=np.int64) % 10)[:, None] * MS)
    received = _receive(send, source, sample)
    check(np.array_equal(_steps(received, sample), expected), "raw gate or MCU clock drift")
    return send, source.clip(min=0), sample, received.clip(min=0), labels


def _clear(index, table):
    """Mask changes against the preceding raw row, never against a modified row."""
    vectors = table[index]
    flip = np.zeros_like(vectors, bool)
    flip[:, 1:] = vectors[:, :-1] * vectors[:, 1:] < 0
    x, y = flip[..., 0], flip[..., 1]
    cleared = np.where(x & y, 0, index + N * x.astype(np.int32) + 2 * N * y.astype(np.int32))
    return cleared, x | y


def sweep(body, mode):
    """Return codes[400,390], labels[400], lookup[39,2] for a 13-decision body.

    Codes and lookup are contiguous int32. HOLD=10000 skips an MCU update,
    zero explicitly sets both axes to zero, positive k gives lookup[k-1].
    The MCU mode already includes the reset. Apply ordinary GMR smoothing once.
    """
    check(mode in MODES, "unknown wire mode")
    body = np.asarray(body)
    check(body.shape == (N, 2) and body.dtype.kind in "iu"
          and int(body.min()) >= -650 and int(body.max()) <= 650, "expected 13x2 integer mm/s")
    body = body.astype(np.int32)
    check((np.abs(body).sum(axis=1) <= 650).all(), "wire budget exceeded")
    lookup = np.tile(body, (3, 1))
    lookup[N:2*N, 0] = 0
    lookup[2*N:, 1] = 0
    table = np.pad(lookup, ((1, 0), (0, 0)))
    send, source, sample, raw, labels = _grid()
    if mode == "stock":
        taken = raw
    elif mode == "mcu":
        taken, _ = _clear(raw, table)
    else:
        first, extra = _clear(source, table)
        taken = (_receive(send, first, sample, extra, source) if mode == "burst"
                 else _receive(send, first, sample))
    taken = np.where(np.any(table != 0, axis=1)[taken], taken, 0)
    return _steps(taken, sample), labels.copy(), lookup
