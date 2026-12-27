"""Optional side observer for the live front/rear stack. No actuator output."""
from collections import Counter
from copy import deepcopy
from threading import Lock

import cv2

from hardware_v3.field.session import STALE_NS
from hardware_v3.stop.log import check
from .front_shadow import FrontShadow
from .edge_signal import Monitor
from .edge_view import VisibleBox


class _Tap:
    def __init__(self,base):
        self.base = base
        self.samples = []

    def __getattr__(self,name):
        return getattr(self.base,name)

    def detect(self,im,camera,t):
        rows = self.base.detect(im,camera,t)
        if camera=="front":
            h,w = im.shape[:2]
            box = None
            if rows:
                x,y,r,b = rows[0]["bbox_xyxy"]
                box = [x*320/w,y*192/h,r*320/w,b*192/h]
            pixels = cv2.resize(im,(320,192),interpolation=cv2.INTER_LINEAR)
            self.samples.append((t,pixels,box))
        return rows


class EdgeShadow(FrontShadow):
    """Call side_step() from a separate, single consumer.

    Queue at most one committed view. The side thread never blocks original
    recognition on inference. Dropping diagnostic frames is allowed. Call
    finish() after joining workers as for FrontShadow. No shared tracker writes.
    """
    def __init__(self,*args,visible=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.edge_tap = _Tap(self.stack.detector)
        self.stack.detector = self.edge_tap
        self.monitor = Monitor(VisibleBox() if visible is None else visible)
        self._side_source = Lock()
        self._side_worker = Lock()
        self._pending_side = None
        self.side_events = []
        self.side_counts = Counter()

    def process(self):
        check(self._side_source.acquire(blocking=False),"one front producer")
        try:
            self.edge_tap.samples.clear()
            result = super().process()
            with self.lock:
                now = self.clock()
                for t,pixels,box in self.edge_tap.samples:
                    stamp = self._stamp(t)
                    paired = self.mail is not None and self.mail[1]["exposure_ns"]["front"]==stamp
                    if not paired and stamp!=self._probe_ns:
                        self.side_counts["uncommitted"] += 1
                        continue
                    if self.closed or not stamp<=now<min(self.end,stamp+STALE_NS):
                        self.side_counts["expired"] += 1
                        continue
                    if self._pending_side is not None:
                        self.side_counts["replaced"] += 1
                    self._pending_side = stamp,pixels,box,paired
            return result
        finally:
            self.edge_tap.samples.clear()
            self._side_source.release()

    def side_step(self):
        check(self._side_worker.acquire(blocking=False),"one side observer")
        try:
            with self.lock:
                job,self._pending_side = self._pending_side,None
                if job is None:
                    return False
                stamp,pixels,box,paired = job
                now = self.clock()
                if self.closed or not stamp<=now<min(self.end,stamp+STALE_NS):
                    self.side_counts["expired"] += 1
                    return True
                ms = round((stamp-self.start)/1e6)
                if ms<=self.monitor.visible.last:
                    self.side_counts["rounded_duplicate"] += 1
                    return True
            try:
                event = self.monitor.step(pixels,ms,box)
            except Exception:
                self.monitor.reset()
                raise
            with self.lock:
                done = self.clock()
                if self.closed or not now<=done<min(self.end,stamp+STALE_NS):
                    self.monitor.reset()
                    self.side_counts["expired"] += 1
                    return True
                self.side_events.append(dict(event,sensor_ns=stamp,begin_ns=now,done_ns=done,paired=paired))
                self.side_counts["measured"] += 1
            return True
        finally:
            self._side_worker.release()

    def finish(self):
        out = super().finish()
        if self._pending_side is not None:
            self.side_counts["undrained"] += 1
            self._pending_side = None
        out["edge_shadow"] = dict(model=self.monitor.detector.digest,threshold=self.monitor.detector.cut,
                                  counts=dict(self.side_counts),events=deepcopy(self.side_events))
        return out
