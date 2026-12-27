"""Timing scenarios for the local Mini D/GMR firmware. No vehicle IO."""
from hashlib import sha256

import numpy as np

from strategy_v2.mini_latency import layout,CUT,ROOT
from strategy_v2 import mini_dispatch_gpu as previous
from hardware_v3.electronics.chassis_link import ZERO

COUNT=15
BLOCKS=4
SEEDS={"fixed":76100000,"noise":76200000}
REFERENCE=ROOT/"results/mini_delivery/match"
# lag,late,repeat are also the paired harness's causal-prefix and replica controls.
ARMS=("lag","late","repeat","ready","sample_wait","sample_ready","zero_wait","zero_ready")
TIMING={name:(3,0,0) for name in ARMS}
PAIRS=(("ready","lag"),("sample_ready","sample_wait"),("lag","sample_wait"),
       ("ready","sample_ready"),("zero_ready","ready"),("zero_wait","lag"),("late","lag"))
UART_US=(len(ZERO)*10*1_000_000+115199)//115200
DT_US=5000
CONTROL=150000
MCU=10000
HEARTBEAT=40000
N=400
# These are phase/jitter stress cases, not measured latency samples.


def batches():
    for d,s in SEEDS.items():
        for b in range(BLOCKS):
            seed=s+b*COUNT
            yield d,seed,layout(seed,COUNT)


def phase(seed):
    d=next((s for s in SEEDS.values() if s<=seed<s+COUNT*BLOCKS),None)
    if d is None:
        raise ValueError("unexpected board")
    i=seed-d
    # Opposite domains use complementary offsets. One clock phase per board.
    j=i+(60 if d==SEEDS["noise"] else 0)
    return (j%8)*5000, ((j//8*3+j%8*7)%10)*1000


def costs(seed):
    # Independent of policy, seat, environment noise and opponent. Same sequence
    # available to all arms, including the unplayed tail beyond the first goal.
    gen=np.random.Generator(np.random.PCG64(seed+347))
    regular=gen.integers(5000,20001,N,dtype=np.int64)
    slow=gen.integers(20001,60001,N,dtype=np.int64)
    return np.where(gen.integers(0,10,N)==0,slow,regular)


def timeline(durations,beat_us,mcu_us,immediate):
    """Time to first MCU sample, with FIFO serialization of a possibly busy heartbeat."""
    dur=np.asarray(durations)
    if (dur.ndim!=1 or not dur.size or dur.dtype.kind not in "iu" or
            np.any(dur>60000) or np.any(dur<0) or not 0<=beat_us<HEARTBEAT or
            not 0<=mcu_us<MCU or type(immediate) is not bool):
        raise ValueError("outside timing experiment")
    base=np.arange(dur.size,dtype=np.int64)*CONTROL
    ready=base+dur.astype(np.int64)
    since=(ready-beat_us)%HEARTBEAT
    prev=ready-since
    # A heartbeat exactly at ready already carries the new value. No second write.
    if immediate:
        send=np.where((since>0)&(prev>=0),np.maximum(ready,prev+UART_US),ready)
    else:
        send=ready+(-since)%HEARTBEAT
    received=send+UART_US
    first=received+(mcu_us-received)%MCU
    if np.any(first-base>=CONTROL):
        raise ValueError("would require a longer command history")
    return first-base


def schedule(group,arms=ARMS):
    """Return first physical step, MCU grid parity and smoothing mode per arm/world."""
    data={}
    result=[]
    for arm in arms:
        for s,_,_ in group:
            if s not in data:
                beat,mcu=phase(s)
                dur=costs(s)
                data[s]=[(timeline(dur,beat,mcu,extra)+DT_US-1)//DT_US for extra in (False,True)]
            wait,early=data[s]
            if arm=="late":
                offsets=np.concatenate([wait[:CUT],early[CUT:]])
            elif arm in ("ready","sample_ready","zero_ready"):
                offsets=early
            elif arm in ("lag","repeat","sample_wait","zero_wait"):
                offsets=wait
            else:
                raise ValueError("unknown arm")
            mode=0 if arm.startswith("sample") else 2 if arm.startswith("zero") else 1
            parity=((phase(s)[1]+DT_US-1)//DT_US)%2
            if np.any(offsets%2!=parity):
                raise ValueError("unaligned controller sample")
            result.append([mode,parity,*offsets])
    return np.array(result,dtype=np.int32)


def legacy(group,arms=previous.ARMS):
    wait=previous.offsets()
    return np.array([[-1,0,*wait[arm]] for arm in arms for _ in group],dtype=np.int32)


def stamp(table):
    return sha256(table.astype("<i4",copy=False).tobytes()).hexdigest()
