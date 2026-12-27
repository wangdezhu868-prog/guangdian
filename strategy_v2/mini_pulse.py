"""Compile host checks into a signed decision index for each physical substep.

A positive code is decision index + 1, its negative requests an inhibited
zero for that decision. Code zero is the initial rest. HOLD means no MCU tick.
The table contains no game trajectory, action, observation or opponent label.
"""
from functools import lru_cache
import numpy as np

from strategy_v2 import mini_gmr as g
from strategy_v2.mini_latency import layout, ROOT, read, digest
from hardware_v3.electronics.delivery import opportunities

SEEDS={"fixed":86100000,"noise":86200000}
ARMS=("lag","late","single","pair","periodic","pair_wait","zero","pair_zero")
COMPARE=("lag","lag","lag","lag","lag","periodic","lag","zero")
TIMING={a:(3,0,0) for a in ARMS}
PRIMARY=("pair","lag")
GAPS={"lag":(),"late":(1550,1600),"single":(350,),"pair":(350,400),"periodic":(),
      "pair_wait":(350,400),"zero":(),"pair_zero":(350,400)}
HOLD=10000
NSTEP=g.N*30
REFERENCE=ROOT/"results/mini_fork"


def batches():
    for domain,initial in SEEDS.items():
        for b in range(4):
            s=initial+b*15
            yield domain,s,layout(s,15)


def compile_clock(costs,beat,mcu,immediate,missing=(),pose_gap=()):
    """Locked heading, enabled 20 Hz pose and feedback. Ages are in microseconds."""
    costs=np.asarray(costs)
    if (costs.dtype.kind not in "iu" or costs.ndim!=1 or not 0<len(costs)<=400
            or np.any(costs<0) or np.any(costs>60000)
            or type(beat)!=int or type(mcu)!=int or not 0<=beat<40000 or not 0<=mcu<10000):
        raise ValueError("bad clock")
    end=len(costs)*g.CONTROL
    decision=np.arange(0,end,g.CONTROL,dtype=np.int64)
    ready=decision+costs.astype(np.int64)
    slots=np.array(list(opportunities(0,end*1000,(ready*1000).tolist(),offset=beat*1000,
                                       on_ready=immediate)),dtype=np.int64)
    send,src=slots[:,0]//1000,slots[:,1]
    def age(gap):
        if any(type(t)!=int or t<=0 or t%50 for t in gap):
            raise ValueError("missing samples must be positive multiples of 50 ms")
        sample=np.arange(0,end,50000,dtype=np.int64)
        good=sample[~np.isin(sample,np.asarray(gap,dtype=np.int64)*1000)]
        def old(t):
            return t-good[np.searchsorted(good,t,side="right")-1]
        return old(ready),old(send)
    fb0,fb=age(missing)
    pose0,pose=age(pose_gap)
    stale=(fb0[src]>=120000)|(pose0[src]>=100000)|(fb>=120000)|(pose>=100000)
    stale|=send-decision[src]>=220000
    # A fresh frame cannot restore a command once its origin has been cancelled.
    blocked=np.maximum.accumulate(np.where(stale,src,-2))==src
    code=np.where(blocked,-(src+1),src+1)
    # FIFO finish times for fixed-size records, including adjacent periodic
    # and ready events. For a tie at ready, opportunities returned one record.
    serial=np.arange(len(send),dtype=np.int64)*g.UART_US
    finish=np.maximum.accumulate(send-serial)+serial+g.UART_US
    sample=np.arange(mcu,end,g.MCU,dtype=np.int64)
    index=np.searchsorted(finish,sample,side="right")
    wire=np.r_[0,code][index]
    steps=(sample+4999)//5000
    mask=steps<end//5000
    result=np.full(end//5000,HOLD,dtype=np.int32)
    result[steps[mask]]=wire[mask]
    return result


@lru_cache(maxsize=128)
def profile(seed,offset,domain,arm,shift=0):
    if not 0<=offset<60:
        raise ValueError("unknown phase slot")
    beat,mcu=g.phase(g.SEEDS[domain]+offset)
    beat=(beat+shift)%g.HEARTBEAT
    ready=arm not in ("periodic","pair_wait")
    costs=g.costs(seed)
    data=compile_clock(costs,beat,mcu,ready,GAPS[arm])
    code=data[data!=HOLD]
    if not np.array_equal(np.unique(np.abs(code[code!=0])),np.arange(1,401)):
        raise ValueError("missing command source")
    old=g.timeline(costs,beat,mcu,ready)
    first=np.flatnonzero((data!=HOLD)&(data!=0))
    start=first[np.r_[True,np.diff(np.abs(data[first]))!=0]]
    if not np.array_equal(start,np.arange(400)*30+(old+4999)//5000):
        raise ValueError("UART and MCU alignment changed")
    data.setflags(write=False)
    return data


def slot(i):
    # Swap adjacent phase slots in alternating blocks. Beat bins no longer
    # encode the parity of the mirrored board seed.
    return i^((i//8)%2)


def schedule(domain,group,shift=0,initial=None):
    unique={s:slot(s-SEEDS[domain]) if initial is None else s-initial for s,_,_ in group}
    codes=np.asarray([profile(s,j,domain,a,shift) for a in ARMS for s,j in unique.items()])
    pos={s:i for i,s in enumerate(unique)}
    refs=np.asarray([[i*len(unique)+pos[s],int(a in ("zero","pair_zero")),
                      ARMS.index(COMPARE[i])*len(group)+j] for i,a in enumerate(ARMS)
                      for j,(s,_,_) in enumerate(group)],np.int32)
    return codes,refs


def stamp(tables):
    return [g.stamp(arr) for arr in tables]
