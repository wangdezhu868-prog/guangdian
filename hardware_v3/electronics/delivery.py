"""Host scheduling diagnostics only. This module is not a serial sender.

Keep only the latest completed decision, as in ros2_controllers' stamped
reference interface. Sampling keeps the last value until the next event
(MuJoCo actuator history, zero-order hold).
"""
from bisect import bisect_right

MS=1_000_000
BEAT=40*MS
CONTROL=150*MS
STEP=5*MS


def opportunities(start,end,ready,*,offset=0,on_ready=False):
    """Yield a theoretical gate opportunity, latest completed row, and heartbeat flag."""
    if (not all(type(t) is int for t in (start,end,offset)) or not 0<=start<end or
            not 0<=offset<BEAT or type(on_ready) is not bool):
        raise ValueError("invalid window")
    ready=tuple(ready)
    if (any(type(t) is not int or not start<=t<=end for t in ready) or
            any(a>b for a,b in zip(ready,ready[1:]))):
        raise ValueError("invalid completion times")
    beats=range(start+offset,end,BEAT)
    times=sorted(set(beats).union(t for t in ready if t<end)) if on_ready else beats
    for t in times:
        yield t,bisect_right(ready,t)-1,t in beats


def arrivals(ready_ns,*,offset=0,on_ready=False):
    """One arrival per 150 ms decision, without feedback loss or safety stops.

    This controlled comparison covers every decision. Reject incomplete schedules,
    decision overruns and ambiguous origins. Actual log analysis uses stop.dispatch.
    """
    n=len(ready_ns)
    if n==0 or any(not i*CONTROL<=t<(i+1)*CONTROL for i,t in enumerate(ready_ns)):
        raise ValueError("decision overrun or missing time")
    delivered=[None]*n
    for now,i,_ in opportunities(0,n*CONTROL+BEAT,ready_ns,offset=offset,on_ready=on_ready):
        if i>=0 and delivered[i] is None:
            delivered[i]=now
    if None in delivered:
        raise ValueError("overwritten decision, needs trace replay")
    return delivered


def history(delivered):
    """Source decision index at each 5 ms physics substep. -1 means initial rest."""
    n=len(delivered)
    if (not n or any(type(t) is not int or t<i*CONTROL for i,t in enumerate(delivered))
            or any(a>=b for a,b in zip(delivered,delivered[1:]))):
        raise ValueError("noncausal or unordered delivery")
    for t in range(0,n*CONTROL,STEP):
        yield bisect_right(delivered,t)-1
