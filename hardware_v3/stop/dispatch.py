"""Passive D/GMR decision delivery audit. A host write completion is not a motor ACK."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .log import check,load

MS=1_000_000


def stats(ns):
    values=sorted(ns)
    if not values:
        return None
    return dict(n=len(values),p50=median(values)/MS,p95=values[(95*len(values)-1)//100]/MS,
                maximum=values[-1]/MS)


def analyze(header,streams):
    segment,=streams["segment"]
    lo,hi=segment["start_ns"],segment["end_ns"]
    policies={p["decision_ns"]:p for p in streams["policy"]}
    frames={c["seq"]:c for c in streams["camera"]}
    tx=streams["tx"]
    before={r["decision_ns"] for r in tx if r["sent_ns"]<lo}
    writes=[w for w in tx if lo<=w["sent_ns"]<=hi]
    check(writes,"no writes inside the segment")
    groups=defaultdict(list)
    latest=-1
    reversions=older_ready=nonzero_old=0
    ready=[(p["ready_ns"],p["decision_ns"]) for p in streams["policy"]]
    index=0
    for w in writes:
        d=w["decision_ns"]
        while index<len(ready) and ready[index][0]<=w["sent_ns"]:
            index+=1
        moving=any(w["body_mm_s"])
        if moving:
            reversions+=d<latest
            older_ready+=index>0 and ready[index-1][1]>d
            nonzero_old+=w["sent_ns"]-d>=220*MS
        latest=max(latest,d)
        group=groups[d]
        check(not group or group[0]["frame_seq"]==w["frame_seq"],"source exposure changed on resend")
        group.append(w)
    # A first write outside the observed segment cannot be assigned an in-window latency.
    first=[v[0] for d,v in groups.items() if lo<=d<=hi and d not in before]
    camera=[(w,frames[w["frame_seq"]]) for w in first if w["frame_seq"] is not None]
    matched=[(w,policies[w["decision_ns"]]) for w in first if w["decision_ns"] in policies]
    eligible=[p for p in policies.values() if lo<=p["decision_ns"]<=hi]
    gaps=[b["sent_ns"]-a["sent_ns"] for a,b in zip(writes,writes[1:])]
    age=lambda w:w["sent_ns"]-w["decision_ns"]
    # Observations strictly before the final write can be classified as superseded
    # only when a newer decision was already observed on the wire inside the window.
    absent=[p for p in eligible if p["decision_ns"] not in groups]
    superseded=sum(any(q["decision_ns"]>p["decision_ns"] and q["decision_ns"] in policies
                       for q in first) for p in absent)
    return dict(source=header["source"],run_id=header["run_id"],clock=header["clock"],
                scope="host_write_only",start_ns=lo,end_ns=hi,writes=len(writes),decisions_written=len(first),
                repeats=sum(len(g)-1 for g in groups.values()),prior_origins=len(groups)-len(first),
                policy_events=len(eligible) if policies else None,
                no_write_before_newer=superseded if policies else None,
                unresolved_at_end=len(absent)-superseded if policies else None,
                unlinked_first_writes=len(first)-len(matched),
                nonzero_reverted_origin=reversions,
                nonzero_older_than_latest_ready_at_write_return=older_ready if policies else None,
                nonzero_age_ge220_at_write_return=nonzero_old,
                gaps_ge120=sum(g>=120*MS for g in gaps),
                intervals_ms=stats(gaps),all_write_age_ms=stats([age(w) for w in writes]),
                first_write_age_ms=stats([age(w) for w in first]),
                first_motion_write_age_ms=stats([age(w) for w in first if any(w["body_mm_s"])]),
                first_zero_write_age_ms=stats([age(w) for w in first if not any(w["body_mm_s"])]),
                first_after_ready_ms=stats([w["sent_ns"]-p["ready_ns"] for w,p in matched]),
                exposure_to_first_ms=stats([w["sent_ns"]-c["sensor_ns"] for w,c in camera]),
                first_write_age_ge150=sum(age(w)>=150*MS for w in first))


def audit(path):
    path=Path(path)
    raw=sha256(path.read_bytes()).hexdigest()
    result=analyze(*load(path))
    check(sha256(path.read_bytes()).hexdigest()==raw,"recording changed")
    return dict(result,sha256=raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("body",type=Path)
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    data=json.dumps(audit(opt.body),indent=2,allow_nan=False)
    if opt.out:
        with opt.out.open("x",encoding="utf8") as f:
            f.write(data+"\n")
    print(data)
