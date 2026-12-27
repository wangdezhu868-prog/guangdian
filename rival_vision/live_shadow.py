"""Live camera observer. No serial connection, motor packet or actuator output."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from threading import Event, Lock

import cv2
import numpy as np

from hardware_v3.field import record, session
from hardware_v3.rival.tracker import PoseBuffer
from hardware_v3.stop.log import boot_id
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.whole294_live import WholePolicy
from strategy_v2.whole294_stream import check, nanos, scalar
from .closed_loop import VIEWS, STEP_NS, Policy, Pending, camera_stack
from .gold_clock import GoldPending
from .policy_use import InputTrace, usage


class LiveShadow:
    """One continuous round per instance. Feed only native raw BGR and onboard poses.

    Acquire callbacks can use different threads. Only the vision worker uses
    CameraStack. Only the decision worker touches SensorLoop and policy state.
    Nothing in this observer provides a chassis command or a control permit.
    """

    def __init__(self, lenses, planes, centers, model_path, *, team, golden=False,
                 alternate=False, phase_ms=0., synthetic_clock=None, run_id=None, timed_gold=False,
                 trace_policy=False, trace_route=False, trace_plan=False):
        check(team in ("red","white") and type(golden) is bool, "team or phase")
        check(run_id is None or (type(run_id) is str and run_id.strip()), "run_id")
        self.run_id = run_id
        self.boot = None
        self.source = "pi" if synthetic_clock is None else "synthetic"
        self.clock = record.now if synthetic_clock is None else synthetic_clock
        self.profiles = {k:deepcopy(lenses[k]["profile"]) for k in VIEWS}
        check(len({p["id"] for p in self.profiles.values()}) == 2, "repeated camera")
        obj = dict(profiles=self.profiles, source=self.source)
        self.phase = round(scalar(phase_ms, "decision phase") * 1e6)
        check(0 <= self.phase < STEP_NS, "decision phase")
        self.maps, self.stack = camera_stack(obj, lenses, planes, centers, alternate)
        self.car = WholePolicy(team, record_only=True, models_root=model_path)
        self.stats = Counter()
        self.trace = InputTrace(session.STALE_NS, self.stats)
        self.trace_policy = trace_policy or trace_route or trace_plan
        self.trace_route = trace_route or trace_plan
        self.trace_plan = trace_plan and golden
        self.loop = SensorLoop(Policy(self.car, timed_gold=timed_gold, trace=self.trace,
                                      trace_policy=trace_policy, policy_clock=self.clock,
                                      trace_route=trace_route, trace_plan=trace_plan))
        self.timed_gold = golden and timed_gold
        self.loop.reset(golden=golden)
        self.team, self.gold, self.alternate = team, golden, alternate
        self.lock = Lock()
        self.start = self.end = self.deadline = None
        self.closed = False
        self.poses = PoseBuffer()
        self.frames = {k:deque(maxlen=3) for k in VIEWS}
        self.last = dict.fromkeys(VIEWS, -1)
        self.mail = None
        self.rows = []
        self.windows = []

    def begin(self):
        """Called on actual round start, after optics and policy initialization."""
        with self.lock:
            check(self.start is None and not self.closed, "one round per observer")
            self.boot = boot_id() if self.source == "pi" else "synthetic"
            self.start = self.clock()
            if self.run_id is None:
                self.run_id = f"shadow-{self.team}-{self.start}"
            self.end = self.start + (60 if self.gold else 120)*10**9
            self.deadline = self.start + self.phase

    def seconds(self, stamp):
        return (stamp-self.start) / 1.e9

    def _accept(self, sample):
        if self.start is None or self.closed:
            return False
        now = self.clock()
        check(type(sample) is int and sample <= now, "future or invalid sample")
        return self.start <= sample and now < self.end

    def pose(self, sample_ns, x_mm, y_mm, yaw_cw_deg):
        with self.lock:
            if not self._accept(sample_ns):
                return False
            values = tuple(scalar(v,"pose") for v in (x_mm,y_mm,yaw_cw_deg))
            check(0 <= values[0] <= 3000 and 0 <= values[1] <= 2000, "pose outside field")
            check(self.poses.push(self.seconds(sample_ns), values), "pose out of order")
            return True

    def image(self, event, profile, bgr):
        """Direct on_frame hook of field.record. Never retain the recorder's buffer."""
        k = event["camera"]
        t, rx, copied = (nanos(event,i) for i in ("sensor_ns","received_ns","copied_ns"))
        check(k in VIEWS and profile == self.profiles[k], "camera profile")
        w,h = profile["size"]
        check(bgr.shape == (h,w,3) and bgr.dtype == np.uint8, "raw BGR")
        check(t <= rx <= copied <= self.clock(), "frame clock")
        with self.lock:
            if not self._accept(t):
                return False
        pixels = bgr.copy()
        with self.lock:
            if not self._accept(t):
                return False
            check(t > self.last[k], "duplicate or late frame")
            self.last[k] = t
            q = self.frames[k]
            if len(q) == q.maxlen:
                self.stats["overwritten"] += 1
            q.append((t,pixels))
            return True

    def _take(self, now):
        """Use newest bracketed pair. Waiting on a future pose never blocks inference."""
        if self.start is None or self.closed or now >= self.end:
            return None
        for q in self.frames.values():
            while q and now-q[0][0] >= session.STALE_NS:
                q.popleft()
                self.stats["expired_input"] += 1
        front, rear = (self.frames[k] for k in VIEWS)
        choices = [(a,b) for a in front for b in rear
                   if abs(a[0]-b[0]) <= session.SKEW_NS
                   and all(self.poses(self.seconds(t)) is not None for t,_ in (a,b))]
        if not choices:
            return None
        pair = max(choices, key=lambda g:(min(g[0][0],g[1][0]), -abs(g[0][0]-g[1][0])))
        for k,(t,_) in zip(VIEWS,pair):
            q = self.frames[k]
            while q[0][0] < t:
                q.popleft()
                self.stats["superseded"] += 1
            q.popleft()
        at = PoseBuffer()
        at.data.extend(self.poses.data)
        return dict(zip(VIEWS,pair)),at

    def process(self):
        """Single vision producer. No lock held during inference or tracking."""
        with self.lock:
            begin = self.clock()
            item = self._take(begin)
        if item is None:
            return False
        pair,at = item
        stamps = {k:v[0] for k,v in pair.items()}
        oldest = min(stamps.values())
        frames = {k:(self.seconds(t), cv2.remap(pixels,*self.maps[k],cv2.INTER_LINEAR))
                  for k,(t,pixels) in pair.items()}
        batch = self.stack.infer(frames,at)
        check(batch is not None and set(batch[3]) == set(VIEWS), "partial camera batch")
        staged = GoldPending(self.stack.tracker) if self.timed_gold else Pending(self.gold)
        now = self.clock()
        fix = None
        if now < self.end and now-oldest < session.STALE_NS:
            fix = self.stack.publish(staged,batch,at,self.seconds(now))
        with self.lock:
            now = self.clock()
            self.stats["processed"] += 1
            if self.closed or now >= self.end or now-oldest >= session.STALE_NS or not staged.calls:
                self.stats["unpublished"] += 1
                return True
            if self.mail is not None:
                self.stats["replaced_observation"] += 1
            self.mail = staged,dict(exposure_ns=stamps,begin_ns=begin,ready_ns=now,
                pieces=len(batch[1]["pieces"]),fix=vars(fix) if fix else None,
                chess_views=batch[1].get("chess_views",batch[1]["views"]))
        return True

    def poll(self):
        """Single decision consumer. Late wakeups skip slots instead of replaying a backlog."""
        with self.lock:
            now = self.clock()
            if self.closed or self.start is None or (now < self.deadline and now < self.end):
                return False
            if now >= self.end:
                self._close(now)
                return True
            missed = (now-self.deadline)//STEP_NS
            self.stats["skipped_ticks"] += missed
            self.deadline += (missed+1)*STEP_NS
            mail,self.mail = self.mail,None
            if self.poses.data:
                t,p = self.poses.data[-1]
                self.loop.pose(t,p[:2])
        observation = None
        if mail:
            staged,meta = mail
            if self.trace.deliver(self.loop, staged, meta["exposure_ns"], meta["ready_ns"],
                                  now, meta["fix"]):
                observation = meta
        previous = self.car.reports[-1] if self.car.reports else None
        cmd = self.trace.tick(self.loop, now, self.seconds(now))
        if self.car.reports and self.car.reports[-1] is not previous:
            check(self.car.reports[-1]["executed"] == 0 and not self.car.released, "observe only")
            self.windows.append(self.car.reports[-1])
        with self.lock:
            done = self.clock()
            if self.closed:
                return False
            if done >= self.end:
                self._close(done)
                return True
            stale = done-now >= STEP_NS
            self.rows.append(dict(tick_ns=now,done_ns=done,observation=observation,
                policy_use=cmd.get("policy_use"),
                action="stop" if stale else cmd["action"],
                reason="late_policy" if stale else cmd.get("decision_reason"),
                ages_s=cmd.get("sample_age_s")))
            if self.timed_gold:
                self.rows[-1]["gold_clock"] = cmd.get("gold_clock")
            if self.trace_policy:
                self.rows[-1]["policy_execution"] = cmd.get("policy_execution")
        return True

    def _close(self, now):
        if not self.closed:
            self.closed = True
            self.mail = None
            for q in self.frames.values():
                q.clear()
            self.rows.append(dict(tick_ns=now,done_ns=now,observation=None,
                                  action="stop",reason="end",ages_s=None,policy_use=None))
            if self.trace_policy:
                self.rows[-1]["policy_execution"] = None

    def finish(self):
        """Call after joining all producers and workers, including on early stop."""
        with self.lock:
            self._close(self.clock())
            fresh = [(r["done_ns"]-min(r["observation"]["exposure_ns"].values()))/1e6
                     for r in self.rows if r["observation"] is not None]
            return dict(clock=session.CLOCK if self.source=="pi" else "synthetic_ns",
                boot=self.boot, run_id=self.run_id,
                source=self.source, team=self.team, golden=self.gold, timed_gold=self.timed_gold,
                start_ns=self.start, deadline_ns=self.end, phase_ms=self.phase/1.e6,
                alternate_chess=self.alternate, shadow_only=True, sent_frames=0,
                first_use_ms=session.quant(fresh), fresh=len(fresh),
                policy_trace_version=1,policy_usage=usage(self.rows,session.quant),
                **({"policy_execution_version":1} if self.trace_policy else {}),
                **({"route_trace_version":1} if self.trace_route else {}),
                **({"plan_trace_version":1} if self.trace_plan else {}),
                fixes=sum(bool((r["observation"] or {}).get("fix")) for r in self.rows),
                counters=dict(self.stats), rejected=dict(self.stack.tracker.rejected),
                windows=self.windows, rows=self.rows)

    def capture(self, args):
        """Use from a Pi bench with an independently subscribed pose callback."""
        check(self.source == "pi" and args.pi is True and not self.closed and self.start is None,
              "new Pi observer and explicit Pi configuration required")
        check(set(record.parse_views(args.views)) == set(VIEWS), "front/rear only")
        with self.workers():
            record.acquire(args,on_ready=self.begin,on_frame=self.image)
        return self.finish()

    @contextmanager
    def workers(self):
        """Workers may start during warmup. Call begin separately at actual match start."""
        stop = Event()
        def run(fn):
            try:
                while not stop.is_set() and not self.closed:
                    if not fn():
                        stop.wait(.005)
            except BaseException:
                with self.lock:
                    self._close(self.clock())
                raise
            finally:
                stop.set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            handles = [pool.submit(run,fn) for fn in (self.process,self.poll)]
            try:
                yield self
            finally:
                stop.set()
                for h in handles:
                    h.result()
                self.finish()
