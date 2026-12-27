"""Preserve short confirmed contacts between two slow diagnostic snapshots."""
from collections import deque
from .reader import CLOCK_PAD_NS,MAX_AGE_MS,FACES,ns,require


class History:
    """Insert every decoded packet including invalid ones; never overwrite current pressed."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.since=None
        self.previous=None
        self.stable=[None]*4
        self.events=deque(maxlen=128)

    def push(self,state):
        t=state["received_ns"]
        if t is None or any(f["reason"] not in (None,"confirming") for f in state["faces"]):
            self.reset()
            return
        if self.previous is not None:
            rx,seq=self.previous
            if not (0<=t-rx<=30_000_000 and state["seq"]==((seq+1)&0xffffffff)):
                self.reset()
        self.previous=t,state["seq"]
        for i,f in enumerate(state["faces"]):
            if not f["valid"]: continue
            old=self.stable[i]
            if old is not None and f["pressed"]!=old:
                self.events.append(dict(face=FACES[i],pressed=f["pressed"],quality=f["quality"],
                                 sample_ns=f["sample_ns"],received_ns=t))
            self.stable[i]=f["pressed"]
        if self.since is None and None not in self.stable: self.since=t

    def between(self,after_ns,now_ns):
        require(ns(after_ns)<ns(now_ns),"window_order")
        supported=(self.since is not None and self.since<=after_ns and
                   0<=now_ns-self.previous[0]<=30_000_000 and
                   now_ns-after_ns<=int(MAX_AGE_MS*1.e6))
        if not supported: return dict(complete=False,events=[])
        changes=[]
        for item in self.events:
            if after_ns<item["received_ns"]<=now_ns:
                age=(now_ns-item["sample_ns"]+CLOCK_PAD_NS)*1.e-6
                if age>MAX_AGE_MS: return dict(complete=False,events=[])
                changes.append(dict(item,age_ms=age))
        return dict(complete=True,events=changes)
