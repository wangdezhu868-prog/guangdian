"""Causal front/rear replay from Pi recordings, never opens a port or camera."""
from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import math

import cv2
import numpy as np

from hardware_v3.electronics.chassis_link import ZERO, command_frame, decode
from hardware_v3.field import calibrate, session
from hardware_v3.rival.tracker import PoseBuffer
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.whole294_live import WholePolicy
from strategy_v2.whole294_stream import check, nanos, scalar, unique, reject
from vision_net.infer import YoloDetector
from .gold_clock import GoldClock, GoldPending
from .infer import GroundDetector
from .pipeline import CameraStack
from .policy_use import InputTrace, usage
from .policy_trace import PolicyTrace

VIEWS = ("front", "rear")
STEP_NS = 150_000_000
PACK = Path(__file__).resolve().parents[1] / "strategy_v2/results/whole294"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
                      parse_constant=reject)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def models(directory=None):
    if directory is not None:
        yield directory
        return
    path = PACK / "mini294_full_lab.zip"
    check(digest(path) == read(PACK / "bundle.json")["sha256"], "whole294 archive hash")
    with TemporaryDirectory() as tmp, ZipFile(path) as archive:
        root = Path(tmp).resolve()
        for name in archive.namelist():
            if not name.startswith("models/") or name.endswith("/"):
                continue
            target = (root / name).resolve()
            check(target.is_relative_to(root / "models"), "invalid model path")
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as f:
                f.write(archive.read(name))
        yield root / "models"


class Policy:
    """Retain each camera's exposure time and coverage through a phase switch."""
    def __init__(self, car, *, timed_gold=False, trace=None, trace_policy=False, policy_clock=None,
                 trace_route=False, trace_plan=False):
        check(type(timed_gold) is bool, "timed_gold must be boolean")
        check(type(trace_policy) is bool, "trace_policy must be boolean")
        check(type(trace_route) is bool, "trace_route must be boolean")
        check(type(trace_plan) is bool, "trace_plan must be boolean")
        self.car = car
        self.timed_gold = timed_gold
        self.trace = trace
        self.execution = (PolicyTrace(policy_clock, trace_route=trace_route, trace_plan=trace_plan)
                          if trace_policy or trace_route or trace_plan else None)
        self.clock = None

    def reset(self, *, golden=False):
        self.car.reset(golden=golden)
        if self.execution is not None:
            self.execution.reset()
        self.clock = GoldClock(self.car.sprint) if golden and self.timed_gold else None

    def command(self, packet, **kwargs):
        current = dict(packet, pieces=[
            dict(hit, age_s=kwargs["elapsed_s"] - hit["last_seen"])
            for hit in packet["pieces"]])
        check(self.car.setting == "observe", "record-only policy required")
        def invoke():
            return (self.clock.decide(self.car, current, **kwargs) if self.clock is not None
                    else self.car.command(current, **kwargs))
        if self.execution is None:
            result = invoke()
        else:
            bot = self.car.sprint if self.car.golden else self.car.regular
            result = self.execution.observe(bot, invoke)
        if self.trace is not None:
            self.trace.used(kwargs, result)
        return result


class AlternatingStack(CameraStack):
    """Full-rate rival views. Only one chess coverage polygon per processed pair."""
    def reset(self):
        super().reset()
        self.next_view = 0

    def infer(self, frames, pose_at, *, pool=None):
        check(set(frames) == set(VIEWS), "alternating inference needs front and rear")
        a, b = VIEWS[self.next_view], VIEWS[1-self.next_view]
        ta, tb = frames[a][0], frames[b][0]
        if abs(ta-tb) > self.tracker.skew + 1.e-9 or pose_at(tb) is None:
            return None
        result = super().infer({a:frames[a]}, pose_at, pool=pool)
        if result is None:
            return None
        version, packet, rival, times = result
        # Tracker associates detections to views and their actual exposure timestamps.
        # MultiBelief gets only a's region. Never insert an empty b polygon.
        packet.update(chess_views=[a], views=[a,b], time_s=max(ta,tb))
        for hit in packet["pieces"]:
            hit["age_s"] = packet["time_s"] - hit["last_seen"]
        rival.extend(self.detector.detect(frames[b][1], b, tb))
        times[b] = tb
        self.next_view = 1-self.next_view
        return version, packet, rival, times


def records(rows, kind):
    times, values = [], []
    check(isinstance(rows, list), kind)
    for row in rows:
        check(set(row) == {"sample_ns", "ready_ns", kind}, "unexpected motion field")
        t, ready = nanos(row, "sample_ns"), nanos(row, "ready_ns")
        check(t <= ready and (not times or (t > values[-1][0] and ready >= times[-1])),
              "noncausal or repeated motion")
        if kind == "pose":
            p = row[kind]
            check(isinstance(p, list) and len(p) == 3, "pose")
            value = tuple(scalar(x, "pose") for x in p)
            check(0 <= value[0] <= 3000 and 0 <= value[1] <= 2000, "pose outside")
        else:
            # Actual 24-byte feedback only. Missing feedback inhibits the preview.
            value = decode(bytes.fromhex(row[kind]))
        times.append(ready)
        values.append((t, value))
    return times, values


def latest(stream, cutoff):
    times, values = stream
    i = bisect_right(times, cutoff)
    return values[i-1] if i else (None, None)


def heartbeat_audit(rows, poses, feedback, heading, start, end, *, on_ready=False):
    """Offline 25 Hz checks, optionally also evaluating immediately at decision completion.

    A failed intermediate check cancels that decision. A disabled sample latches
    the diagnostic off. No byte stream is returned or written to the car.
    """
    from hardware_v3.electronics.delivery import opportunities
    from hardware_v3.stop.log import actual_velocity
    from hardware_v3.stop.dispatch import stats
    times = [r["preview_ns"] for r in rows]
    check(all(start <= r["decision_ns"] <= r["preview_ns"] for r in rows) and
          all(a["decision_ns"] < b["decision_ns"] for a,b in zip(rows,rows[1:])),
          "noncausal decisions")
    gates = Counter()
    last_blocked = -1
    disabled = False
    fb_cursor = 0
    max_age = 0
    trace,first,first_valid = [], {}, {}
    for now,j,beat in opportunities(start,end,times,on_ready=on_ready):
        while fb_cursor < len(feedback[0]) and feedback[0][fb_cursor] <= now:
            disabled |= feedback[1][fb_cursor][1].disabled
            fb_cursor += 1
        r = rows[j] if j >= 0 else None
        frame = ZERO
        if disabled:
            status = "disabled"
        elif r is None or r["preview_gate"] != "ok":
            status = "no_valid_decision"
        else:
            age = now-r["decision_ns"]
            pt, pose = latest(poses, now)
            ft, fb = latest(feedback, now)
            if age >= 220_000_000:
                status = "old_decision"
            elif pt is None or now-pt >= 100_000_000:
                status = "old_pose"
            elif ft is None or now-ft >= 120_000_000:
                status = "old_feedback"
            elif j == last_blocked:
                status = "cancelled"
            else:
                x, y = r["request_m_s"]
                frame,status = command_frame(dict(action=r["action"],vx_m_s=x,vy_m_s=y),
                    now=(now-start)*1.e-9,cmd_time=(r["decision_ns"]-start)*1.e-9,
                    pose_time=(pt-start)*1.e-9,feedback_time=(ft-start)*1.e-9,
                    yaw_cw=math.radians(pose[2]),heading_cw=heading,feedback=fb,
                    permit=True,stopped=False)
            if status != "ok":
                last_blocked = j
            else:
                max_age = max(age,max_age)
                first_valid.setdefault(j,now)
        check(status=="ok" or frame==ZERO,"inhibited heartbeat")
        gates[status] += 1
        if j>=0:
            first.setdefault(j,now)
        trace.append(dict(slot_ns=now,periodic=beat,origin=None if r is None else r["decision_ns"],
                          status=status,body_mm_s_mrad_s=list(actual_velocity(frame))))
    return dict(gates=dict(gates),slots=len(trace),max_ok_age_ms=max_age/1.e6,
                disabled_latched=disabled,transmitted=0,on_ready=on_ready,
                ready_wait_ms=stats([t-times[j] for j,t in first.items()]),
                first_ok_age_ms=stats([t-rows[j]["decision_ns"] for j,t in first_valid.items()]),
                distinct_ok=len(first_valid),unserved=sum(t<end and j not in first for j,t in enumerate(times)),
                trace=trace)


class Pending:
    """Store tracker results privately until the end of processing."""
    def __init__(self, golden):
        self.golden, self.calls = golden, []

    def camera(self, *args):
        self.calls.append(("camera", args))
        return True

    def radar(self, *args):
        self.calls.append(("radar", args))
        return True

    def deliver(self, loop):
        for channel, args in self.calls:
            check(getattr(loop, channel)(*args), "repeated publication")


def schedule(groups, poses, start, end, seconds, clock, drops):
    """Single worker. At each free instant take the latest fully ready group."""
    samples = [t for t,_ in poses[1]]
    ready = []
    for group in groups:
        i = bisect_left(samples, max(e["sensor_ns"] for e in group))
        bracket = poses[0][i] if i < len(samples) else end + 1
        ready.append(max(bracket, max(e["copied_ns"] for e in group)))
    index = seen = 0
    at = PoseBuffer()
    while index < len(groups):
        begin = max(clock[0], ready[index], start)
        if begin > end:
            drops["pending_at_end"] += len(groups)-index
            return
        j = bisect_right(ready, begin) - 1
        drops["superseded"] += j - index
        index = j + 1
        while seen < len(poses[0]) and poses[0][seen] <= begin:
            ns, p = poses[1][seen]
            check(at.push(seconds(ns), p), "pose buffer")
            seen += 1
        group = groups[j]
        if begin - min(e["sensor_ns"] for e in group) >= session.STALE_NS:
            drops["expired_before_compute"] += 1
        elif any(at(seconds(e["sensor_ns"])) is None for e in group):
            drops["pose_missing"] += 1
        else:
            yield begin, group, at


def camera_stack(obj, lenses, planes, centers, alternate):
    check(set(obj["profiles"]) == set(VIEWS) == set(planes) == set(centers) == set(lenses), "front/rear only")
    maps = {}
    for k in VIEWS:
        lens, plane = lenses[k], planes[k]
        maps[k] = calibrate.prepare(obj, k, lens)
        check(plane["camera"] == k and plane["source"] == obj["source"]
              and plane["profile"] == lens["profile"] and plane["plane_z_mm"] == 17
              and plane["image_size_px"] == lens["profile"]["size"]
              and plane["lens_spec"] == calibrate.lens_spec(lens), "unmatched rectification")
    factory = AlternatingStack if alternate else CameraStack
    return maps, factory(planes, centers=centers, chess=YoloDetector(threads=1),
                         detector=GroundDetector(threads=1))


def replay(folder, motion, lenses, planes, centers, car, lag_ms, *, alternate=False, phase_ms=0.,
           timed_gold=False, trace_policy=False, trace_route=False, trace_plan=False):
    """One round. No labels, simulator opponent positions or precomputed detections."""
    obj = session.load(folder)
    check(set(obj["profiles"]) == set(VIEWS) == set(planes) == set(centers), "front/rear only")
    check(set(motion) == {"session_sha256", "clock", "source", "start_ns", "end_ns", "team",
                          "golden", "heading_cw_deg", "poses", "feedback"}, "motion keys")
    check(motion["session_sha256"] == digest(folder / "session.json")
          and motion["source"] == obj["source"] and motion["clock"] == session.CLOCK,
          "different recording, clock or source")
    start, end = (nanos(motion, k) for k in ("start_ns", "end_ns"))
    gold = motion["golden"]
    check(type(gold) is bool and motion["team"] in ("red", "white"), "team/phase")
    check(car.regular.side == int(motion["team"] == "white"), "wrong team")
    check(obj["origin_ns"] <= start < end <= start + (60 if gold else 120) * 10**9, "round time")
    lag = None if lag_ms is None else round(scalar(lag_ms, "latency") * 1e6)
    check(lag is None or 0 < lag <= 1_000_000_000, "invalid latency")
    phase = round(scalar(phase_ms, "decision phase") * 1e6)
    check(0 <= phase < STEP_NS, "phase must be in [0, 150) ms")
    heading = math.radians(scalar(motion["heading_cw_deg"], "heading"))
    poses = records(motion["poses"], "pose")
    feedback = records(motion["feedback"], "feedback_hex")
    for times, samples in (poses, feedback):
        check(all(start <= t <= ready <= end for (t,_), ready in zip(samples, times)),
              "sample outside round")
    check(poses[0], "onboard pose log required")
    maps, stack = camera_stack(obj, lenses, planes, centers, alternate)
    drops = Counter()
    trace = InputTrace(session.STALE_NS, drops)
    loop = SensorLoop(Policy(car, timed_gold=timed_gold, trace=trace, trace_policy=trace_policy,
                             trace_route=trace_route, trace_plan=trace_plan))
    trace_route = trace_route or trace_plan
    loop.reset(golden=gold)
    groups = list(session.pairs(*(session.saved(obj, k) for k in VIEWS),
                                limit=session.skew_limit(obj)))
    groups = [g for g in groups if min(e["sensor_ns"] for e in g) >= start
              and max(e["copied_ns"] for e in g) <= end]
    check(groups, "no saved pair within this round")
    rows, windows, work, ages = [], [], [], []
    timing, controls, stops, gates = [], [], Counter(), Counter()
    seconds = lambda ns: (ns - start) / 1.e9
    worker = [start]
    jobs = schedule(groups, poses, start, end, seconds, worker, drops)
    job = next(jobs, None)
    pending = None
    deadline, available = start + phase, start
    feedback_cursor, disabled = 0, False
    while True:
        # A single consumer cannot begin another decision before returning.
        now = min(end, max(deadline, available))
        if now < end:
            skipped = (now - deadline) // STEP_NS
            if skipped:
                drops["skipped_ticks"] += skipped
            deadline += (1 + skipped) * STEP_NS
        t = seconds(now)
        ptime, pose = latest(poses, now)
        if pose is not None:
            loop.pose(seconds(ptime), pose[:2])
        fix, piece_count, captured, ready_ns = None, None, None, None
        mail = None
        while True:
            if pending is not None:
                if worker[0] > now:
                    break
                staged, event, observation = pending
                if staged.calls:
                    if mail is not None:
                        drops["replaced_observation"] += 1
                    mail = pending
                pending = None
                job = next(jobs, None)
            if job is None or job[0] > now:
                break
            begin, group, at = job
            staged = GoldPending(stack.tracker) if gold and timed_gold else Pending(gold)
            tic = perf_counter()
            frames = {e["camera"]: (seconds(e["sensor_ns"]),
                      calibrate.frame(folder, obj, e, maps[e["camera"]])) for e in group}
            batch = stack.infer(frames, at)
            check(batch is not None and set(batch[3]) == set(VIEWS), "missing calibrated view")
            stamp = {e["camera"]: e["sensor_ns"] for e in group}
            before_tracker = begin + (lag or math.ceil((perf_counter() - tic) * 1.e9))
            observation = None
            if before_tracker - min(stamp.values()) < session.STALE_NS:
                observation = stack.publish(staged, batch, at, seconds(before_tracker))
            duration = math.ceil((perf_counter() - tic) * 1.e9)
            timing.append(duration / 1.e6)
            worker[0] = begin + (lag or duration)
            if worker[0] - min(stamp.values()) >= session.STALE_NS:
                staged.calls.clear()
                drops["expired_after_compute"] += 1
            work.append(dict(camera_ns=stamp, begin_ns=begin, ready_ns=worker[0],
                             chess_views=batch[1].get("chess_views", batch[1]["views"]),
                             published_ns=None, measured_ns=duration, pieces=len(batch[1]["pieces"])))
            pending = staged, work[-1], observation
        # Overwrite the complete result, including any rival hit. An older
        # unconsumed radar callback must not leak out of a replaced mailbox.
        if mail is not None and now < end:
            staged, event, observation = mail
            if trace.deliver(loop, staged, event["camera_ns"], event["ready_ns"], now,
                             None if observation is None else vars(observation)):
                fix, piece_count = observation, event["pieces"]
                captured, ready_ns = event["camera_ns"], event["ready_ns"]
                event["published_ns"] = now
        previous = car.reports[-1] if car.reports else None
        tic = perf_counter()
        if now == end and now - start < (60 if gold else 120) * 10**9:
            cmd = dict(action="stop", decision_reason="recording_end", vx_m_s=0., vy_m_s=0.)
        else:
            cmd = trace.tick(loop, now, t)
        policy_ns = math.ceil((perf_counter() - tic) * 1.e9)
        controls.append(policy_ns / 1.e6)
        preview_time = min(end, now if lag else now + policy_ns)
        available = preview_time
        if now < end and preview_time == end:
            # The live consumer closes instead of publishing across the buzzer.
            drops["unfinished_policy"] += 1
            continue
        if preview_time - now >= STEP_NS:
            cmd.update(action="stop", decision_reason="late_policy", vx_m_s=0., vy_m_s=0.)
        if captured and preview_time < end:
            ages.append((preview_time - min(captured.values())) / 1.e6)
        if car.reports and car.reports[-1] is not previous:
            check(car.reports[-1]["executed"] == 0 and not car.released, "non-observation policy")
            windows.append(car.reports[-1])
        if cmd["action"] == "stop":
            stops[cmd.get("decision_reason", "policy_stop")] += 1
        ftime, _ = latest(feedback, now)
        pt, current_pose = latest(poses, preview_time)
        ft, fb = latest(feedback, preview_time)
        while feedback_cursor < len(feedback[0]) and feedback[0][feedback_cursor] <= preview_time:
            disabled |= feedback[1][feedback_cursor][1].disabled
            feedback_cursor += 1
        # Offline "what if permitted" calculation. No real gate, no writes.
        preview, status = command_frame(
            cmd, now=seconds(preview_time), cmd_time=t, feedback_time=seconds(ft) if fb else -1.,
            pose_time=seconds(pt) if current_pose else -1., feedback=fb,
            yaw_cw=math.radians(current_pose[2]) if current_pose else 0., heading_cw=heading,
            permit=not disabled, stopped=False)
        if fb and not disabled and (preview_time - ft >= 120_000_000 or
                                   pt is None or preview_time - pt >= 100_000_000):
            preview, status = ZERO, "stale"
        if preview_time == end:
            preview, status = ZERO, "ended"
        if cmd["action"] == "stop" or status != "ok":
            check(preview == ZERO, "nonzero inhibited preview")
        gates[status] += 1
        rows.append(dict(decision_ns=now, camera_ns=captured, ready_ns=ready_ns,
                         preview_ns=preview_time, pieces=piece_count,
                         preview_pose_ns=pt, preview_feedback_ns=ft, policy_use=cmd.get("policy_use"),
                         pose_ns=ptime, feedback_ns=ftime, fix=None if fix is None else vars(fix),
                         action=cmd["action"], reason=cmd.get("decision_reason"),
                         ages_s=cmd.get("sample_age_s"), request_m_s=[cmd["vx_m_s"], cmd["vy_m_s"]],
                         preview_gate=status, preview_frame_hex=preview.hex()))
        if gold and timed_gold:
            rows[-1]["gold_clock"] = cmd.get("gold_clock")
        if trace_policy or trace_route:
            rows[-1]["policy_execution"] = cmd.get("policy_execution")
        if now == end:
            break
    if pending:
        drops["in_flight"] += 1
    return dict(source=obj["source"], session_sha256=motion["session_sha256"],
                heartbeat=heartbeat_audit(rows, poses, feedback, heading, start, end),
                heartbeat_ready=heartbeat_audit(rows, poses, feedback, heading, start, end,on_ready=True),
                team=motion["team"], golden=gold, timed_gold=gold and timed_gold,
                alternate_chess=alternate, offline_only=True, sent_frames=0,
                policy_trace_version=1, policy_usage=usage(rows, session.quant),
                **({"policy_execution_version":1} if trace_policy or trace_route else {}),
                **({"route_trace_version":1} if trace_route else {}),
                **({"plan_trace_version":1} if trace_plan and gold else {}),
                assumed_latency_ms=lag_ms, phase_ms=phase_ms, local_image_through_tracker_ms=session.quant(timing),
                fresh_exposure_to_preview_ms=session.quant(ages), jobs=work,
                local_policy_ms=session.quant(controls), local_over_budget=sum(v > (lag_ms or 150.) for v in timing),
                decisions=len(rows), pairs=len(groups), processed=len(timing), dropped=dict(drops),
                fixes=sum(r["fix"] is not None for r in rows), rejected=dict(stack.tracker.rejected),
                policy_stops=dict(stops), preview_gates=dict(gates), windows=windows, rows=rows)


def synthetic(folder, *, front_lead_ms=0.):
    """Same raw Pi layout. No target labels are passed to replay."""
    from hardware_v3.rival.rig import ideal_calibrations
    from hardware_v3.rival.tracker import NOMINAL
    from .scenes import scene
    start = 1_000_000_000
    lead = round(scalar(front_lead_ms, "synthetic front lead") * 1e6)
    check(0 <= lead <= session.SKEW_NS, "demo skew outside camera pairing limit")
    profiles = {k: dict(id=k, size=[320,192], optics="ideal") for k in VIEWS}
    matrix = [[130.,0.,160.],[0.,145.,96.],[0.,0.,1.]]
    lenses = {k: dict(model="pinhole", K=matrix, D=[0.]*5, rectified_K=matrix,
                      source="synthetic", camera=k, profile=profiles[k], reject=[]) for k in VIEWS}
    rig = ideal_calibrations(plane_z_mm=17., max_depth_mm=1100.)
    planes = {k: dict(rig[k], pixels_per_mm=.5, source="synthetic", camera=k,
                      profile=profiles[k], lens_spec=calibrate.lens_spec(lenses[k])) for k in VIEWS}
    events, poses, feedback = [], [], []
    for i in range(19):
        t = start + STEP_NS * i
        for dt in ([0, 50_000_000, 100_000_000] if i < 18 else [0]):
            poses.append(dict(sample_ns=t+dt, ready_ns=t+dt, pose=[450.,1000.,0.]))
        if i != 14:
            feedback.append(dict(sample_ns=t, ready_ns=t,
                                 feedback_hex=(bytes([123]) + bytes(21) + bytes([123,125])).hex()))
        if 6 <= i <= 9 or i == 18:
            continue
        for k in VIEWS:
            im,_ = (scene(726161, target=True, pose=(710.-i*6.,-130.+i*10.,.13)) if k == "front"
                    else scene(726166, target=False, pose=(310.,0.,0.)))
            name = f"{k}_{i}.png"
            session.save_image(folder/name, im)
            exposure = t+50_000_000 - (lead if k == "front" else 0)
            events.append(dict(camera=k, image=name, storage="saved", sensor_ns=exposure,
                               received_ns=t+55_000_000, copied_ns=t+60_000_000))
    session.write(folder/"session.json", dict(schema=1, clock=session.CLOCK, origin_ns=start,
                  period_ns=STEP_NS, profiles=profiles, source="synthetic", events=events))
    motion = dict(session_sha256=digest(folder/"session.json"), clock=session.CLOCK,
                  source="synthetic", start_ns=start, end_ns=start+18*STEP_NS, team="red",
                  golden=False, heading_cw_deg=0., poses=poses, feedback=feedback)
    return motion, lenses, planes, {k:NOMINAL[k] for k in VIEWS}


def demo(model_path, lag_ms=75., *, alternate=False, phase_ms=0., timed_gold=False,
         front_lead_ms=0., trace_policy=False, trace_route=False, trace_plan=False):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        m, *config = synthetic(folder, front_lead_ms=front_lead_ms)
        car = WholePolicy("red", record_only=True, models_root=model_path)
        return [replay(folder, dict(m, golden=gold), *config, car, lag_ms,
                       alternate=alternate, phase_ms=phase_ms, timed_gold=timed_gold,
                       trace_policy=trace_policy, trace_route=trace_route, trace_plan=trace_plan)
                for gold in (False, True)]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="optional extracted models/ directory")
    p.add_argument("--alternate-chess", action="store_true")
    p.add_argument("--trace-policy", action="store_true", help="trace policy head and skill execution")
    p.add_argument("--trace-route", action="store_true", help="include policy, opponent and active route inputs")
    p.add_argument("--trace-plan", action="store_true", help="include route and golden candidate search inputs")
    p.add_argument("--timed-gold", action="store_true",
                   help="use per-exposure opponent fixes and velocities in gold")
    p.add_argument("--demo-front-lead-ms", type=float,
                   help="synthetic only, front exposure precedes rear by 0 to 35 ms")
    p.add_argument("--phase-ms", type=float, default=0.)
    p.add_argument("--out", type=Path, required=True)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--demo", action="store_true")
    sel.add_argument("--recording", type=Path)
    p.add_argument("--motion", type=Path)
    p.add_argument("--lenses", type=Path)
    p.add_argument("--planes", type=Path)
    p.add_argument("--centers", type=Path)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--latency-ms", type=float)
    timing.add_argument("--measured", action="store_true")
    args = p.parse_args()
    options = (args.motion, args.lenses, args.planes, args.centers)
    if args.demo and any(x is not None for x in options):
        p.error("demo cannot take measurement inputs")
    if not args.demo and args.demo_front_lead_ms is not None:
        p.error("--demo-front-lead-ms is for synthetic images only")
    if not args.demo and (any(x is None for x in options) or
                          (not args.measured and args.latency_ms is None)):
        p.error("recording needs motion, lenses, planes, centers and measured or latency-ms")
    if args.out.exists():
        p.error("choose a new output path")
    cv2.setNumThreads(1)
    with models(args.models) as root:
        if args.demo:
            reports = demo(root, None if args.measured else
                           (75. if args.latency_ms is None else args.latency_ms),
                           alternate=args.alternate_chess, phase_ms=args.phase_ms,
                           timed_gold=args.timed_gold, front_lead_ms=args.demo_front_lead_ms or 0.,
                           trace_policy=args.trace_policy, trace_route=args.trace_route, trace_plan=args.trace_plan)
        else:
            motion = read(args.motion)
            car = WholePolicy(motion["team"], record_only=True, models_root=root)
            lenses, planes = ({k:read(d/(k+".json")) for k in VIEWS}
                              for d in (args.lenses, args.planes))
            reports = [replay(args.recording, motion, lenses, planes, read(args.centers),
                              car, args.latency_ms, alternate=args.alternate_chess,
                              phase_ms=args.phase_ms, timed_gold=args.timed_gold,
                              trace_policy=args.trace_policy, trace_route=args.trace_route, trace_plan=args.trace_plan)]
    session.write(args.out, reports)
    for r in reports:
        print({k:({a:b for a,b in v.items() if a!="trace"} if k.startswith("heartbeat") else v)
               for k,v in r.items() if k not in ("rows", "windows", "jobs")})


if __name__ == "__main__":
    main()
