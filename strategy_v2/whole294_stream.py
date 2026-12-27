"""Causal, read-only bridge for one regulation game. No device or motor access."""
from copy import deepcopy
from pathlib import Path
import json
import math

from strategy_v2.flow_stream import SensorLoop
from strategy_v2.portable_runtime import _camera_coverage, _field_pose, _finite_pair

CHANNELS = ("pose", "camera", "radar")
IDENTITY = ("clock", "boot", "run_id", "start_ns", "source")
CLOCK = "CLOCK_BOOTTIME"
WINDOWS = (102, 105, 111)


def check(cond, text):
    if not cond:
        raise ValueError(text)


def scalar(x, label):
    check(type(x) in (int, float) and math.isfinite(x), label)
    return float(x)


def nanos(v, key):
    x = v[key]
    check(type(x) is int and 0 <= x < 1 << 63, key + " needs integer nanoseconds")
    return x


def pair(x, label, field=False):
    check(type(x) in (tuple, list) and len(x) == 2, label)
    for a in x:
        scalar(a, label)
    return (_field_pose if field else _finite_pair)(label, x)


def polygon(vertices):
    """A single convex visible region in world mm. [] forbids negative evidence."""
    check(isinstance(vertices, list) and len(vertices) <= 128, "visible_polygon_mm")
    pts = [pair(xy, "visible_polygon_mm") for xy in vertices]
    # Validate through the actual deployment helper including its radius-inset contract.
    _camera_coverage(dict(visible_polygon_mm=pts))
    if pts:
        check(len(set(pts)) == len(pts), "repeated coverage vertex")
        sign = 1 if sum(x*v - y*u for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1])) > 0 else -1
        for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1]):
            check(all(sign*((u-x)*(b-y)-(v-y)*(a-x)) >= -1.e-6 for a,b in pts),
                  "coverage must be a single convex polygon")
    return [list(xy) for xy in pts]


def camera_packet(packet, time, strict, start, stamp):
    check(packet["frame"] == "field" and packet["units"] == "mm", "camera requires field mm")
    check(isinstance(packet["pieces"], list) and len(packet["pieces"]) <= 32, "complete single frame required")
    # Do not turn missing coverage into the simulator's four ideal cones.
    check(not strict or "visible_polygon_mm" in packet, "missing calibrated coverage")
    coverage = polygon(packet.get("visible_polygon_mm", []))
    rows = []
    for v in packet["pieces"]:
        check(type(v) is dict, "invalid detection")
        det = deepcopy(v)
        pair([det["x"], det["y"]], "piece", True)
        check(det.get("team", "unknown") in ("red", "white", "unknown", None), "piece team")
        for name in ("team_confidence", "kind_confidence", "confidence"):
            if name in det:
                check(0 <= scalar(det[name], name) <= 1, name)
        if det.get("value") is not None:
            check(scalar(det["value"], "piece value") in (0,1,2,3,5,10), "piece value")
        if "observed" in det:
            check(type(det["observed"]) is bool, "observed")
        if "misses" in det:
            check(type(det["misses"]) is int and det["misses"] >= 0, "misses")
        age = scalar(det.get("age_s", 0.), "piece age")
        check(age >= 0, "negative age")
        if strict:
            # Strict input accepts only raw hits belonging to this exposure.
            if "last_seen_ns" in det:
                check(nanos(det, "last_seen_ns") == stamp, "mixed exposure")
            check("last_seen" not in det and age == 0 and det.get("observed", True)
                  and not det.get("misses", 0), "use only current raw detections")
            seen = (stamp - start) / 1.e9
        else:
            check("last_seen_ns" not in det, "mixed clock")
            seen = scalar(det.get("last_seen", time-age), "last_seen")
            check(0 <= seen <= time, "invalid detection exposure")
            if det.get("observed") is False and ("last_seen" not in det or det.get("misses") != 0):
                continue
        det["last_seen"] = seen
        rows.append(det)
    return dict(frame="field", units="mm", pieces=rows, visible_polygon_mm=coverage)


class ExposurePolicy:
    """SensorLoop keeps the latest original packet. Compute its age only at actual use."""
    def __init__(self, car):
        self.car = car
        self.used = None
        check(getattr(car, "setting", "observe") == "observe", "observation mode required")

    def reset(self, *, golden=False):
        check(not golden, "regulation only")
        self.car.reset(golden=False)

    def command(self, packet, **kwargs):
        check(getattr(self.car, "setting", "observe") == "observe", "observation mode required")
        current = deepcopy(packet)
        for hit in current["pieces"]:
            hit["age_s"] = max(hit.get("age_s", 0.), kwargs["elapsed_s"] - hit["last_seen"])
        self.used = dict(new_cam=bool(kwargs["new_cam"]), new_radar="tracker_opponent_xy" in kwargs)
        return self.car.command(current, **kwargs)


class Stream:
    """Single consumer, one complete sequence per instance, records in decision order."""
    def __init__(self, car):
        self.loop = SensorLoop(ExposurePolicy(car))
        self.identity = None
        self.last = -1
        self.stamps = {}
        self.available = {}
        self.bad = {}
        self.coverage = None
        self.decision = None
        self.strict = None

    def _clock(self, row):
        check(type(row) is dict, "expected object")
        strict = "decision_ns" in row
        if strict:
            check(not set(row)-set(IDENTITY)-set(CHANNELS)-{"decision_ns","schema"}, "unexpected frame keys")
            check(type(row.get("schema", 1)) is int and row.get("schema", 1) == 1, "schema")
            check(row["clock"] == CLOCK and row["source"] in ("pi","synthetic"), "clock/source")
            for k in ("run_id", "boot"):
                check(type(row[k]) is str and row[k].strip(), k)
            start = nanos(row,"start_ns")
            now = nanos(row,"decision_ns")
            identity = tuple(row[k] for k in IDENTITY)
            check(0 <= now-start <= 120_000_000_000, "decision outside round")
            elapsed = (now-start)/1.e9
        else:
            check(not set(row)-set(CHANNELS)-{"tick"}, "unexpected legacy frame keys")
            start = 0.
            now = elapsed = scalar(row["tick"], "tick")
            identity = ("round_seconds",)
            check(0 <= elapsed <= 120.0000001, "tick outside round")
        check(self.identity is None or identity == self.identity, "mixed run, boot or clock")
        check(now > self.last, "non-increasing decision")
        return strict, identity, start, now, elapsed

    def _measurement(self, key, m, strict, start, now):
        check(type(m) is dict, key)
        names = {"pose":{"xy"}, "radar":{"xy","velocity"},
                 "camera":{"frame","units","pieces","visible_polygon_mm"}}[key]
        if strict:
            origin = "sensor_ns" if key == "camera" else "sample_ns"
            names.update((origin, "received_ns", "ready_ns"))
            sample_at, received, ready = (nanos(m, k) for k in (origin, "received_ns", "ready_ns"))
            check(start <= sample_at <= received <= ready <= now, key+" unavailable at decision")
            t = (sample_at-start)/1.e9
        else:
            names.add("time")
            sample_at = t = scalar(m["time"], key+" time")
            check(0 <= t <= now, "future "+key)
            received = ready = None
        check(not set(m)-names, "unexpected "+key+" keys")
        old = self.stamps.get(key)
        check(old is None or (sample_at > old[0] and
              (not strict or (received >= old[1] and ready >= old[2]))), key+" repeated or out of order")
        check(sample_at > self.bad.get(key,-1), "pre-loss "+key+" measurement")
        if key == "camera":
            args = (t, camera_packet(m,t,strict,start,sample_at))
        else:
            args = (t, pair(m["xy"],key,True))
            if key == "radar" and m.get("velocity") is not None:
                args += (pair(m["velocity"], "velocity"),)
        return args, (sample_at,received,ready)

    def feed(self, row):
        strict,identity,start,now,t = self._clock(row)
        # Validate the entire update first. A malformed sensor must not leave other deltas committed.
        updates = {k:self._measurement(k,row[k],strict,start,now)
                   for k in CHANNELS if row.get(k) is not None}
        self.identity, self.last, self.strict = identity, now, strict
        self.decision = t
        for k in CHANNELS:
            if k in updates:
                args, stamps = updates[k]
                check(getattr(self.loop,k)(*args), k+" not accepted")
                self.stamps[k] = self.available[k] = stamps
                if k == "camera":
                    self.coverage = args[1]["visible_polygon_mm"]
            elif k in row:
                # Explicit null is a failed observation. A missing key is a slower asynchronous stream.
                self.bad[k] = now
                self.available.pop(k, None)
                if k == "camera":
                    self.coverage = None
                with self.loop.lock:
                    self.loop.data.pop(k, None)
        self.loop.policy.used = None
        result = self.loop.tick(t)
        audit = {}
        for k in CHANNELS:
            if k not in self.available:
                audit[k] = None
                continue
            a,b,c = self.available[k]
            if strict:
                origin = "sensor_ns" if k == "camera" else "sample_ns"
                audit[k] = {origin:a,"received_ns":b,"ready_ns":c,"age_ns":now-a}
            else:
                audit[k] = dict(time_s=a,age_s=now-a)
        result["evidence"] = dict(updates=list(updates),lost=[k for k in CHANNELS if k in row and row[k] is None],
                                  delivered=self.loop.policy.used, channels=audit,
                                  visible_polygon_mm=deepcopy(self.coverage))
        if strict:
            result["evidence"]["decision_ns"] = now
        if self.loop.recover:
            # Do not reinsert the same consumed radar/camera packet after a policy reset.
            for k in self.loop.consumed:
                if k in self.available and self.loop.data[k][0] <= self.loop.consumed[k]:
                    with self.loop.lock:
                        self.loop.data.pop(k,None)
                    self.available.pop(k,None)
                    if k == "camera":
                        self.coverage = None
        return result


def feed(loop, row):
    check(isinstance(loop,Stream), "use Stream(car) for exposure and coverage validation")
    return loop.feed(row)


def replay(car, rows):
    loop = Stream(car)
    signals, windows, stops, failures = {}, [], [], []
    count = 0
    for i, v in enumerate(rows, 1):
        before = car.reports[-1] if car.reports else None
        try:
            result = loop.feed(v)
        except (TypeError,KeyError,ValueError,OverflowError,IndexError) as exc:
            raise ValueError("record "+str(i)+" "+str(exc)) from exc
        count += 1
        now = loop.decision
        reason = result.get("decision_reason", "none")
        signals[reason] = signals.get(reason,0)+1
        if result.get("action") == "stop":
            check(result["vx_m_s"] == 0 and result["vy_m_s"] == 0, "nonzero stop")
            stops.append([now, reason])
            failures.append(result["evidence"])
        if car.reports and car.reports[-1] is not before and abs(car.reports[-1]["t"]-now)<1.e-7 and result.get("action") != "stop":
            item = car.reports[-1].copy()
            check(item["executed"] == 0 and not car.released, "requires observe mode")
            item.update(ages=result.get("sample_age_s"), evidence=result["evidence"])
            windows.append(item)
    check(count > 0, "empty log")
    return dict(records=count, last=loop.decision, windows=windows, stops=stops, stop_evidence=failures,
                missed=[s for i,s in enumerate(WINDOWS) if not any(w["index"] == i for w in windows)],
                reasons=signals, observation_only=True,
                session=dict(zip(IDENTITY,loop.identity)) if loop.strict else dict(clock="round_seconds",source="legacy"))


def sample(team, drop=None):
    """Backwards-compatible synthetic seconds source. Never tagged as a hardware run."""
    from strategy_v2.reserve_log import sample as previous
    check(team in ("red","white") and drop in (None,*CHANNELS), "team/drop")
    yield from previous(team,drop)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def reject(token):
    raise ValueError("invalid number "+token)


def parse(f):
    for i,line in enumerate(f,1):
        try:
            yield json.loads(line,object_pairs_hook=unique,parse_constant=reject)
        except ValueError as exc:
            raise ValueError("invalid JSON on line "+str(i)+" "+str(exc)) from exc


def write(path,lines):
    with Path(path).open("x", encoding="utf8") as f:
        for row in lines:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
