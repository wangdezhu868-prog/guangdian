"""Low-memory analysis of measured frame-to-policy timing.

Recorded evidence only. Choosing a phase here changes neither the camera nor
the caller. Lost stereo pairs cannot be recovered from a decision log.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median


def check(condition,reason):
    if not condition:
        raise ValueError(reason)

MS = 1_000_000
AGE = 150*MS


def timings(trace):
    """Match by originating front exposure, never by adjacency or publication order."""
    check(trace["sent_frames"]==0 and trace["shadow_only"],
          "requires a read-only 150 ms observer")
    side = {}
    for e in trace["edge_shadow"]["events"]:
        if not e["paired"]:
            continue
        t = e["sensor_ns"]
        check(type(t) is int and t not in side and t<=e["begin_ns"]<=e["done_ns"],"invalid side clock")
        side[t] = e["done_ns"]
    records = {}
    for row in trace["rows"]:
        tick = row["tick_ns"]
        meta = row["observation"]
        if meta:
            front,rear = (meta["exposure_ns"][name] for name in ("front","rear"))
            ready = meta["ready_ns"]
            check(front not in records and trace["start_ns"]<=min(front,rear)
                  and max(front,rear)<=meta["begin_ns"]<=ready<=tick,"invalid primary clock")
            done = side.pop(front,None)
            check(done is None or ready<=done,"result before primary completion")
            records[front] = dict(ms=(front-trace["start_ns"])/MS,front=front,rear=rear,ready=ready,
                                  done=done,delivery=tick,used=None)
        use = (row.get("policy_use") or {}).get("camera")
        if use:
            t = use["exposure_ns"]["front"]
            rec = records.get(t)
            check(rec and rec["used"] is None and use["delivered_ns"]==rec["delivery"]<=tick
                  and use["ready_ns"]==rec["ready"] and use["exposure_ns"]["rear"]==rec["rear"],
                  "policy exposure mismatch")
            rec["used"] = tick
    return list(records.values()),len(side)


def classify(rec):
    tick = rec["used"]
    start = min(rec["front"],rec["rear"])
    if tick is None:
        return "unused"
    if tick-start>AGE:
        return "old"
    if rec["done"] is None:
        return "missing_side"
    return "usable" if rec["done"]<=tick else "late_side"


def projection(records,start,phase_ms,slack_ms,until=None):
    """Keep one newest primary per virtual deadline. Do not wait for side work."""
    check(0<=phase_ms<150 and 0<=slack_ms<75,"phase or margin outside range")
    first = start+round(phase_ms*MS)
    slot = {}
    expired = 0
    for v in records:
        t = first+max(0,(v["ready"]-first+AGE-1)//AGE)*AGE
        if until is not None and t>=until:
            expired += 1
            continue
        if t not in slot or slot[t]["ready"]<v["ready"]:
            slot[t] = v
    slack = []
    for t,v in slot.items():
        if v["done"] is None:
            continue
        spare = min(t-v["done"],min(v["front"],v["rear"])+AGE-t)
        if spare>=slack_ms*MS:
            slack.append(spare/MS)
    return dict(phase_ms=phase_ms,usable=len(slack),superseded=len(records)-len(slot)-expired,
                median_slack_ms=round(median(slack),3) if slack else None)


def analyze(trace, *, slack_ms=5):
    records,unmatched = timings(trace)
    flags = Counter(classify(v) for v in records)
    origin = trace["start_ns"]
    if origin is None:
        check(not records,"missing start clock")
        origin = 0
    nominal = trace["phase_ms"]
    last = trace["rows"][-1] if trace["rows"] else {}
    until = last["tick_ns"] if last.get("reason")=="end" else None
    grid = [projection(records,origin,x,slack_ms,until) for x in range(150)]
    def rank(v):
        dist = abs(nominal-v["phase_ms"])
        return v["usable"],-v["superseded"],v["median_slack_ms"] or 0.,-min(dist,150-dist)
    best = max(grid,key=rank)
    return dict(source=trace["source"],sent_frames=0,delivered=len(records),actual=dict(flags),
                no_delivery=unmatched,margin_ms=slack_ms,observed_phase_ms=nominal,
                fixed=projection(records,origin,nominal,slack_ms,until),
                candidate=best if best["usable"] else None,
                samples=[dict(front_ms=v["ms"],result=classify(v),
                              side_slack_ms=None if v["done"] is None or v["used"] is None
                              else round((v["used"]-v["done"])/MS,3)) for v in records])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("--slack-ms",type=int,default=5)
    args = parser.parse_args()
    if args.trace.suffix==".gz":
        import gzip
        raw = gzip.decompress(args.trace.read_bytes())
    else:
        raw = args.trace.read_bytes()
    data = json.loads(raw)
    print(json.dumps(analyze(data.get("trace",data),slack_ms=args.slack_ms),indent=2))
