"""Offline pixel trends from PhaseShadow.finish() or a wrapped phase replay.

Call analyze(live.finish()) after joining the workers. Only front image space
is observed. Ego motion, target identity and range are unknown. No hardware,
model, policy or control path is loaded.
"""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from .lane_open import SLOPE, STRIDE, edges
from .phase_timing import AGE, MS, check, timings

# hardware_v3.field.session.SKEW_NS, without importing OpenCV on a log reader.
SKEW_NS = 35*MS


def _trend(stamps, xs):
    # Same six pairwise slopes as lane_open.measure, retaining sub-ms spacing.
    slope = median((xs[j]-xs[i])*1e9/(stamps[j]-stamps[i])
                   for i,j in combinations(range(4),2))
    delta = xs[-1]-xs[0]
    return dict(delta=round(delta,3), slope=round(slope,3),
                outward=delta>=STRIDE and slope>=SLOPE)


def _point(event, cut):
    hit = event.get("proposal")
    for side in (1,-1):
        values = edges(hit, side, cut)
        if values is not None:
            return dict(sensor_ns=event["sensor_ns"], paired=event["paired"],
                        done_ns=event["done_ns"], score=hit["score"], side=side,
                        inner=values[0], center=values[1])
    return None


def _window(row, first, last, events, stamps, probes, cut, tolerance):
    a,b = first["sensor_ns"],last["sensor_ns"]
    tick = row["tick_ns"]
    row["previous_front_ns"] = a
    # Do not filter on score before checking the complete exposure sequence.
    # Additional, missing or substituted events may not produce a fit.
    middle = [e for e in events[bisect_right(stamps,a):bisect_left(stamps,b)]
              if e["done_ns"]<=tick]
    if len(middle)<2:
        return "pending","intermediate_unavailable"
    if len(middle)!=2 or any(e["paired"] for e in middle):
        return "missing","intermediate_sequence"
    if probes is not None:
        for e in middle:
            p = probes.get(e["sensor_ns"])
            if not p or p.get("done_ns",tick+1)>tick:
                return "pending","probe_unavailable"
            if p["outcome"]!="updated" or p["done_ns"]>e["begin_ns"]:
                return "missing","uncommitted_probe"
    times = [a, *(e["sensor_ns"] for e in middle), b]
    row["sensor_ns"] = times
    if any(abs(y-x-50*MS)>tolerance for x,y in zip(times,times[1:])):
        return "missing","cadence"
    points = [first, *(_point(e,cut) for e in middle), last]
    if not all(points):
        return "missing","intermediate_rejected"
    if any(p["side"]!=first["side"] for p in points):
        return "missing","mixed_sides"
    row.update(points=points, side=first["side"])
    for channel in ("inner","center"):
        row[channel] = _trend(times,[p[channel] for p in points])
    return "observed","four_points"


def analyze(data, *, cut=.20, jitter_ms=10.):
    """One result per decision tick, excluding the terminal stop record.

    pending means unavailable as of the tick, including lost side results.
    No later completion time is exposed or used to repair an old endpoint.
    missing covers an absent primary, rejected positive or invalid window.
    observed reports signed outward image displacement (px) and rate (px/s)
    on the original 320x192 detector grid. No odometry is assumed.
    """
    check(.2<=cut<=1 and 0<=jitter_ms<25, "invalid score or jitter")
    trace = data.get("trace",data)
    records,_ = timings(trace)
    by_use = {r["used"]:r for r in records if r["used"] is not None}
    events = sorted(trace["edge_shadow"]["events"],key=lambda e:e["sensor_ns"])
    stamps = [e["sensor_ns"] for e in events]
    primary = {}
    for e in events:
        check(type(e["paired"]) is bool and all(type(e[k]) is int for k in
              ("sensor_ns","begin_ns","done_ns")) and
              trace["start_ns"]<=e["sensor_ns"]<=e["begin_ns"]<=e["done_ns"],
              "invalid edge clock")
        if e["paired"]:
            primary[e["sensor_ns"]] = e
    probes = None
    if "front_shadow" in trace:
        probes = {}
        for p in trace["front_shadow"]["events"]:
            check(p["sensor_ns"] not in probes, "duplicate probe")
            probes[p["sensor_ns"]] = p
    phase = round(trace.get("phase_ms",0)*MS)
    results = []
    previous = prior_slot = None
    for raw in trace["rows"]:
        if raw.get("reason")=="end":
            break
        tick = raw["tick_ns"]
        start = trace["start_ns"]
        check(type(tick) is int and tick>=start+phase and
              (not results or tick>results[-1]["tick_ns"]), "invalid decision clock")
        slot = (tick-start-phase)//AGE
        rec = by_use.get(tick)
        row = dict(tick_ns=tick, at_ms=(tick-start)/MS)
        results.append(row)
        prior = previous if prior_slot==slot-1 else None
        previous,prior_slot = None,slot
        if not rec:
            row.update(state="missing", reason="unused_main" if raw["observation"] else "no_main")
            continue
        front,rear = rec["front"],rec["rear"]
        row.update(front_ns=front, rear_ns=rear, ready_ns=rec["ready"],
                   delivery_ns=rec["delivery"])
        if rec["delivery"]!=tick or tick-min(front,rear)>AGE or abs(front-rear)>SKEW_NS:
            row.update(state="missing", reason="delayed_old_or_skewed_main")
            continue
        event = primary.get(front)
        if event is None or event["done_ns"]>tick:
            row.update(state="pending", reason="main_side_unavailable")
            continue
        check(event["begin_ns"]>=rec["ready"],"side work before primary completion")
        row["side_done_ns"] = event["done_ns"]
        previous = _point(event,cut)
        if previous is None:
            row.update(state="missing", reason="main_rejected")
        elif prior is None:
            row.update(state="missing", reason="no_previous_main")
        else:
            row["state"],row["reason"] = _window(row,prior,previous,events,stamps,
                                                 probes,cut,round(jitter_ms*MS))
    return dict(source=trace["source"], scope="front_pixels_only", cut=cut,
                jitter_ms=jitter_ms, start_ns=trace["start_ns"],
                counts=dict(Counter(r["state"] for r in results)), rows=results)


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as f:
        return json.load(f)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--cut", type=float, default=.20)
    parser.add_argument("--jitter-ms", type=float, default=10.)
    args = parser.parse_args()
    print(json.dumps(analyze(read(args.trace),cut=args.cut,jitter_ms=args.jitter_ms),
                     indent=2,allow_nan=False))
