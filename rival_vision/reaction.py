"""Offline audit of delivered opponent fixes, policy calls and simulated gate opportunities."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from hardware_v3.electronics.delivery import opportunities
from hardware_v3.stop.log import actual_velocity, check, stamp
from .shadow_eval import MS, NS, check_usage, evaluate, stats
from .policy_trace import annotate

GATES = ("heartbeat", "heartbeat_ready")


def playback(report):
    """Normalize playback clock names for the existing policy input checker."""
    rows = report["rows"]
    start = stamp(report["heartbeat"]["trace"][0]["slot_ns"])
    end = stamp(rows[-1]["decision_ns"])
    phase = round(report["phase_ms"]*MS)
    check(0 <= phase < 150*MS and start < end <= start+(60 if report["golden"] else 120)*NS
          and rows[0]["decision_ns"] == min(start+phase,end), "round boundary")
    check(rows[-1]["preview_ns"] == end and rows[-1]["preview_gate"] == "ended"
          and rows[-1]["action"] == "stop" and rows[-1]["policy_use"] is None, "missing end stop")
    jobs = {}
    previous = start
    for job in report["jobs"]:
        pair = job["camera_ns"]
        first, last = min(map(stamp,pair.values())), max(pair.values())
        begin, ready = stamp(job["begin_ns"]), stamp(job["ready_ns"])
        check(set(pair) == {"front","rear"} and start <= first <= last <= begin <= ready
              and last-first <= 35*MS and previous <= begin <= end, "camera job order")
        previous = ready
        at = job["published_ns"]
        if at is not None:
            check(ready <= stamp(at) < end and at-first < 300*MS and at not in jobs,
                  "invalid single-slot delivery")
            jobs[at] = job
    output = []
    previous_tick, previous_done, last_exposure = start-1, start, {}
    for r in rows:
        at, done = stamp(r["decision_ns"]), stamp(r["preview_ns"])
        check(previous_tick < at and previous_done <= at <= done <= end, "decision order")
        previous_tick, previous_done = at, done
        if report["assumed_latency_ms"] is not None:
            check(at == done, "fixed-delay replay has no measured policy clock")
        values = r["request_m_s"]
        check(len(values) == 2 and all(type(v) in (int,float) and math.isfinite(v) for v in values),
              "invalid request")
        vector = actual_velocity(bytes.fromhex(r["preview_frame_hex"]))
        check((r["preview_gate"] == "ok" or not any(vector)) and
              (r["action"] != "stop" or (not any(values) and r["preview_gate"] != "ok")),
              "motion in inhibited preview")
        obs = None
        job = jobs.pop(at,None)
        if job is None:
            check(all(r[k] is None for k in ("camera_ns","ready_ns","fix","pieces")),
                  "observation without delivery")
        else:
            check(all(r[k] == job[k] for k in ("camera_ns","ready_ns","pieces"))
                  and all(t > last_exposure.get(k,start-1) for k,t in r["camera_ns"].items()),
                  "wrong or repeated delivery")
            last_exposure = r["camera_ns"]
            obs = dict(exposure_ns=r["camera_ns"],ready_ns=r["ready_ns"],fix=r["fix"])
        output.append(dict(r,tick_ns=at,done_ns=done,observation=obs))
    check(not jobs and report["decisions"] == len(rows), "unmatched delivery or decision")
    check_usage(dict(report,rows=output,start_ns=start))
    return start,end,output


def gate_index(report, name, start, end, rows):
    """Rebuild the serving decision for every slot, including stops and overwritten calls."""
    gate = report[name]
    immediate = name == "heartbeat_ready"
    check(gate["transmitted"] == 0 and gate["on_ready"] is immediate, "expected offline gate")
    done = [r["done_ns"] for r in rows]
    slots = opportunities(start,end,done,on_ready=immediate)
    by_origin, counts = {}, Counter()
    last_slot = last_ok = None
    disabled, blocked = False, set()
    for (t,j,beat), s in zip(slots, gate["trace"], strict=True):
        row = rows[j] if j >= 0 else None
        origin = row["tick_ns"] if row else None
        check(stamp(s["slot_ns"]) == t and s["periodic"] is beat and s["origin"] == origin,
              "gate time or origin")
        status, vector = s["status"], s["body_mm_s_mrad_s"]
        counts[status] += 1
        check(len(vector) == 3 and all(type(x) is int and -32768 <= x <= 32767 for x in vector)
              and (status == "ok" or not any(vector)), "invalid gate vector")
        disabled |= status == "disabled"
        if disabled:
            check(status == "disabled", "disabled latch lost")
        elif row is None or row["preview_gate"] != "ok":
            check(status == "no_valid_decision", "invalid decision passed gate")
        elif t-origin >= 220*MS:
            check(status == "old_decision", "stale decision passed gate")
        elif status == "ok":
            check(j not in blocked, "cancelled decision reused")
            if t == done[j]:
                check(tuple(vector) == actual_velocity(bytes.fromhex(row["preview_frame_hex"])),
                      "ready gate differs from preview")
        else:
            check(status in ("old_pose","old_feedback","invalid","stationary","stale","inhibit")
                  or (status == "cancelled" and j in blocked), "invalid gate status")
            blocked.add(j)
        if origin is not None:
            item = by_origin.setdefault(origin,dict(first_gate_ns=t, first_status=status,
                first_ok_ns=None, first_block_ns=None, block_reason=None, first_nonzero_ns=None,
                first_slot_change_ns=None, first_slot_change_status=None,
                prior_ok_available=last_ok is not None, first_changed_ok_ns=None))
            if last_slot is not None and vector != last_slot and item["first_slot_change_ns"] is None:
                item.update(first_slot_change_ns=t, first_slot_change_status=status)
            if status != "ok" and item["first_block_ns"] is None:
                item.update(first_block_ns=t,block_reason=status)
            if status == "ok":
                if item["first_ok_ns"] is None:
                    item["first_ok_ns"] = t
                if any(vector) and item["first_nonzero_ns"] is None:
                    item["first_nonzero_ns"] = t
                if last_ok is not None and vector != last_ok and item["first_changed_ok_ns"] is None:
                    item["first_changed_ok_ns"] = t
                last_ok = vector
        last_slot = vector
    check(gate["gates"] == dict(counts) and gate["slots"] == sum(counts.values())
          and gate["disabled_latched"] is disabled and
          gate["distinct_ok"] == sum(x["first_ok_ns"] is not None for x in by_origin.values()),
          "gate summary differs")
    return by_origin


def gate_outcome(index, event, next_done, end):
    item = index.get(event["used_ns"])
    if item is None:
        return dict(outcome="overwritten" if next_done < end else "end_before_gate",
                    first_gate_ns=None, first_ok_ns=None, first_changed_ok_ns=None)
    ok = item["first_ok_ns"]
    if ok is None:
        return dict(item,outcome="blocked")
    outcome = ("changed" if item["first_changed_ok_ns"] is not None else
               "unchanged" if item["prior_ok_available"] else "no_prior_ok")
    return dict(item, outcome=outcome, exposure_to_ok_ms=(ok-event["exposure_ns"])/MS,
                ready_to_ok_ms=(ok-event["ready_ns"])/MS, done_to_ok_ms=(ok-event["done_ns"])/MS)


def audit(report):
    """No gate times are inferred from live shadows. Never infer a network call from tick parity."""
    live = report.get("shadow_only") is True
    check(live != (report.get("offline_only") is True) and report["sent_frames"] == 0
          and report["source"] in ("pi","synthetic") and type(report["golden"]) is bool,
          "only no-transmit observer or replay archives")
    check(report.get("policy_trace_version") == 1, "policy use unavailable in legacy records")
    if live:
        evaluate(report,lambda _:(None,None),dict(kind="none"))
        start, rows = report["start_ns"], report["rows"]
        end, gates = min(report["deadline_ns"],rows[-1]["tick_ns"]), {}
    else:
        start,end,rows = playback(report)
        gates = {k:gate_index(report,k,start,end,rows) for k in GATES}
    measured = live or report["assumed_latency_ms"] is None
    events, calls, used, previous_result = {}, [], [], None
    for i,row in enumerate(rows):
        obs, use = row["observation"], row["policy_use"]
        tick, done = row["tick_ns"], row["done_ns"]
        if obs and obs["fix"] is not None:
            f, stamps = obs["fix"], obs["exposure_ns"]
            views = f["cameras"]
            check(views and len(set(views)) == len(views) and set(views) <= set(stamps), "fix views")
            t = max(stamps[k] for k in views)
            check((not events or t > next(reversed(events))) and
                  (not report["golden"] or report.get("timed_gold") or t == max(stamps.values()))
                  and abs(round(f["time_s"]*NS) - (t-start)) <= 1, "wrong fix clock")
            events[t] = dict(exposure_ns=t, ready_ns=obs["ready_ns"], delivered_ns=tick,
                             used_ns=None, done_ns=None, status="not_used", cameras=views)
        if use is None:
            continue
        late = row["reason"] == "late_policy"
        calls.append(dict(tick_ns=tick,done_ns=done,duration_ms=(done-tick)/MS if measured else None,
                          new_camera=use["camera"] is not None, new_fix=use["fix"] is not None,
                          late=late,action=row["action"]))
        if use["fix"] is not None:
            event = events[use["fix"]["exposure_ns"]]
            check(event["used_ns"] is None, "repeated fix")
            event.update(used_ns=tick,done_ns=done,status="late" if late else "used",
                         exposure_to_use_ms=(tick-event["exposure_ns"])/MS,
                         ready_to_use_ms=(tick-event["ready_ns"])/MS,
                         used_after_delivery=tick > event["delivered_ns"], action=row["action"],
                         forward_ns=None, request_changed=None, preview_gate=row.get("preview_gate"))
            if previous_result is not None and not live and not late:
                event["request_changed"] = row["request_m_s"] != previous_result["request_m_s"]
            for name,index in gates.items():
                event[name] = gate_outcome(index,event,rows[i+1]["done_ns"],end)
            used.append(event)
        if not late:
            previous_result = row
    check(report["fixes"] == len(events), "delivered fix count")
    schedules = {}
    for name in gates:
        statuses = Counter(e[name]["outcome"] for e in used)
        schedules[name] = dict(outcomes=dict(statuses),first_ok_only_ms=stats(
            [e[name]["exposure_to_ok_ms"] for e in used if e[name]["first_ok_ns"] is not None]))
    if gates:
        paired = [(e["heartbeat"]["first_ok_ns"]-e["heartbeat_ready"]["first_ok_ns"])/MS
                  for e in used if all(e[k]["first_ok_ns"] is not None for k in GATES)]
        schedules.update(both_ok=len(paired), periodic_minus_ready_ms=stats(paired))
    evidence = annotate(report,rows,calls,used,live)
    return dict(source=report["source"],golden=report["golden"],start_ns=start,end_ns=end,
                session_sha256=report.get("session_sha256"),run_id=report.get("run_id"),
                scope="shadow_no_gates" if live else "hypothetical_gates", transmitted=0,
                **evidence,causal_effect="unknown",
                measured_policy_time=measured, delivered=len(events),used=len(used),
                not_used=len(events)-len(used),late=sum(e["status"]=="late" for e in used),
                first_delivered_exposure_ns=next(iter(events),None),
                first_used_exposure_ns=used[0]["exposure_ns"] if used else None,
                call_count=len(calls),call_ms=stats([c["duration_ms"] for c in calls]) if measured else None,
                schedules=schedules,events=list(events.values()),calls=calls)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("record",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    raw = args.record.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    reports = data if isinstance(data,list) else [data]
    check(reports, "empty archive")
    results = [audit(r) for r in reports]
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(input_sha256=sha256(raw).hexdigest(),runs=results), f, allow_nan=False, indent=2)
    for r in results:
        print({k:r[k] for k in ("scope","golden","delivered","used","not_used","schedules")})


if __name__ == "__main__":
    main()
