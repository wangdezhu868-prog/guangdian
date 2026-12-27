"""Opt-in extra front exposures for LiveShadow. No command or publication path.

Use .image for the primary stream and .front for explicitly selected intermediate
front exposures. Alternatively, for aligned 20 Hz capture only, configure
pair_offset_ms to the primary exposure phase relative to begin(). Then pass
both native streams to .image as usual, including via .capture(). This static
split requires measured phase alignment. Inspect the recorded primary counts.

One process() worker. A primary pair always takes precedence. ONNX calls that
already started cannot be interrupted. A primary arrival during such a call
discards the auxiliary result and gets the next producer turn immediately.
"""
from copy import deepcopy
from threading import Lock

import cv2
import numpy as np

from hardware_v3.field import session
from hardware_v3.rival.tracker import PoseBuffer
from strategy_v2.whole294_stream import check, nanos, scalar
from .front_probe import FrontProbe, history
from .live_shadow import LiveShadow, STEP_NS


class FrontShadow(LiveShadow):
    """The unmodified LiveShadow remains the default observer."""

    def __init__(self, *args, pair_offset_ms=None, **kwargs):
        offset = (None if pair_offset_ms is None else
                  round(scalar(pair_offset_ms, "pair offset") * 1e6))
        check(offset is None or 0 <= offset < STEP_NS, "pair offset")
        super().__init__(*args, **kwargs)
        self.pair_offset_ns = offset
        self.front_probe = FrontProbe(self.stack, self.maps)
        self.front_events = []
        self._pending_front = None
        self._producer = Lock()
        self._main_ns = self._probe_ns = -1

    def image(self, event, profile, bgr):
        """Optional exposure-based split. Receipt time and frame count do not set phase."""
        if self.pair_offset_ns is not None and self.start is not None:
            t = nanos(event, "sensor_ns")
            phase = (t-self.start-self.pair_offset_ns) % STEP_NS
            if min(phase, STEP_NS-phase) > 20_000_000:
                if event["camera"] == "front":
                    return self.front(event, profile, bgr)
                check(event["camera"] == "rear" and profile == self.profiles["rear"],
                      "camera profile")
                with self.lock:
                    if not self._accept(t):
                        return False
                    check(t > self.last["rear"], "duplicate or late frame")
                    self.last["rear"] = t
                    self.stats["front_split_rear_skipped"] += 1
                return False
        return super().image(event, profile, bgr)

    def front(self, event, profile, bgr):
        """Offer a fresh front-only sample. Never offer it to image() as well."""
        check(event["camera"] == "front" and profile == self.profiles["front"], "camera profile")
        t, rx, copied = (nanos(event, k) for k in ("sensor_ns", "received_ns", "copied_ns"))
        check(t <= rx <= copied <= self.clock(), "frame clock")
        w,h = profile["size"]
        check(bgr.dtype == np.uint8 and bgr.shape == (h,w,3), "raw BGR")
        with self.lock:
            if not self._accept(t):
                return False
        im = bgr.copy()
        with self.lock:
            if not self._accept(t):
                return False
            check(t > self.last["front"], "duplicate or late frame")
            self.last["front"] = t
            now = self.clock()
            self._drop_pending("superseded", now)
            entry = dict(sensor_ns=t, received_ns=rx, copied_ns=copied, queued_ns=now,
                         outcome="queued", published=False)
            self.front_events.append(entry)
            self._pending_front = entry, im
            return True

    def _stamp(self, t):
        return self.start + round(t*1e9)

    def _log(self, entry, reason, now):
        self.stats["front_"+reason] += 1
        latest = self._stamp(self.poses.data[-1][0]) if self.poses.data else None
        entry.update(outcome=reason, done_ns=now, latest_pose_at_done_ns=latest)

    def _drop_pending(self, reason, now):
        if self._pending_front is not None:
            self._log(self._pending_front[0], reason, now)
            self._pending_front = None

    def _close(self, now):
        self._drop_pending("closed", now)
        super()._close(now)

    def _take(self, now):
        """Called by LiveShadow.process under its lock. Keep primary scheduling intact."""
        rear = self.frames["rear"]
        while rear and rear[0][0] <= self._probe_ns:
            rear.popleft()
            self.stats["front_older_rear_skipped"] += 1
        item = super()._take(now)
        if item is not None:
            self._main_ns = max(t for t,_ in item[0].values())
            if self._pending_front and self._pending_front[0]["sensor_ns"] <= self._main_ns:
                self._drop_pending("pair_priority", now)
        return item

    def _stop_reason(self, t, now):
        if self.closed or now >= self.end:
            return "closed"
        if now-t >= session.STALE_NS or (now-t)/1e9 >= self.stack.tracker.max_age-1e-9:
            return "expired"
        if t <= max(self._main_ns, self._probe_ns):
            return "out_of_order"
        return None

    def _reserve(self):
        with self.lock:
            if self._pending_front is None:
                return None
            entry, im = self._pending_front
            t = entry["sensor_ns"]
            now = self.clock()
            reason = self._stop_reason(t, now)
            if reason:
                self._drop_pending(reason, now)
                return None
            if any(self.frames.values()):
                entry["waited_for_pair"] = True
                return None
            at = PoseBuffer(self.poses.max_gap)
            at.data.extend(self.poses.data)
            exposure = self.seconds(t)
            p = at(exposure)
            if p is None:
                entry["waited_for_pose"] = True
                return None
            times = [self._stamp(s) for s,_ in at.data]
            check(t <= times[-1] <= now and entry["queued_ns"] <= now, "clock reversal")
            entry.update(begin_ns=now, latest_pose_ns=times[-1], pose=list(p),
                         pose_lo_ns=max(s for s in times if s <= t),
                         pose_hi_ns=min(s for s in times if s >= t))
            self._pending_front = None
            return entry, im, at

    def _probe(self, entry, im, at):
        """Split FrontProbe.consume at the detector boundary to measure actual latency."""
        probe = self.front_probe
        t = entry["sensor_ns"]
        exposure = self.seconds(t)
        tracker = self.stack.tracker
        check(probe.generation == self.stack.generation, "camera stack reset")
        check(exposure > max(probe.last,tracker.last_packet,tracker.last), "front time order")
        pixels = cv2.remap(im, *probe.maps, cv2.INTER_LINEAR)
        rows = self.stack.detector.detect(pixels, "front", exposure)
        detected = self.clock()
        check(detected >= entry["begin_ns"], "clock reversal")
        check(all(d["camera"] == "front" and d["time_s"] == exposure for d in rows),
              "unexpected front time")
        entry.update(detected_ns=detected, detections=len(rows))
        # Isolate mutable state until *both* detection and tracking have completed.
        # In particular, a timeout must not seed the following primary frame.
        with self.lock:
            if self._cancel(entry, detected):
                return
        trial = deepcopy(tracker)
        now = self.clock()
        with self.lock:
            if self._cancel(entry, now):
                return
        entry["update_ns"] = now
        check(self.seconds(now) >= trial.now, "nonmonotone front update")
        internal = trial.update(rows, at, self.seconds(now))
        check(trial.last_packet == tracker.last_packet, "front-only update published")
        with self.lock:
            done = self.clock()
            check(done >= now, "clock reversal")
            if self._cancel(entry, done):
                return
            self.stack.tracker = trial
            self._probe_ns = t
            probe.last = exposure
            entry.update(internal_fix=internal is not None, state=history(trial))
            self._log(entry, "updated", done)

    def _cancel(self, entry, now):
        check(self.front_probe.generation == self.stack.generation, "camera stack reset")
        reason = self._stop_reason(entry["sensor_ns"], now)
        if not reason and any(self.frames.values()):
            reason = "main_arrived"
        if reason:
            self._log(entry, reason, now)
            return True
        return False

    def process(self):
        check(self._producer.acquire(blocking=False), "only one vision producer")
        try:
            if super().process():
                return True
            task = self._reserve()
            if task is None:
                return False
            try:
                self._probe(*task)
            except Exception:
                with self.lock:
                    self._log(task[0], "error", self.clock())
                raise
            if task[0]["outcome"] == "main_arrived":
                super().process()
            return True
        finally:
            self._producer.release()

    def finish(self):
        result = super().finish()
        result["front_shadow"] = dict(version=1, pair_offset_ns=self.pair_offset_ns,
            state_last_relative_to_start=True, events=deepcopy(self.front_events))
        return result
