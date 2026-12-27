"""Offline reversal delay for translation axes using estimated UART completion times.

Concept adapted from the neutral interval in ArduPilot Rover MOT_REV_DELAY:
https://github.com/ArduPilot/ardupilot/blob/master/libraries/AR_Motors/AP_MotorsUGV.cpp
Here an input is an already gated *body* command, never individual motor PWM.
Only zeros can be substituted. Never store an action to dispatch in the future.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check
from . import phase_wire as wire

hb = wire.hb
MS = wire.MS


def neutral(trace, hold=hb.TICK):
    """Each axis must have a continuous neutral interval before changing sign.

    A slot arriving during the delay may be suppressed, never rescheduled.
    The next input must pass the upstream checks independently. Account for
    queueing before estimating how long the first zero remains at the receiver.
    """
    check(type(hold) is int and hold>=hb.TICK,"less than one sampling period")
    rows = wire.transform(trace,"stock")
    sign, neutral_at = [0,0], [None,None]
    available = 0
    previous = -1
    for row in rows:
        slot = row["slot_ns"]
        raw = row[wire.VECTOR]
        check(type(slot) is int and slot>previous and len(raw)==3 and
              all(type(v) is int for v in raw) and raw[2]==0 and sum(map(abs,raw))<=650,"invalid slot")
        check(not any(raw) or (row["status"]=="ok" and type(row["origin"]) is int and
                              0<=row["origin"]<=slot and slot-row["origin"]<220*MS),"inhibited command")
        previous = slot
        available = max(available,slot)+hb.UART
        out = list(raw)
        for axis,value in enumerate(raw[:2]):
            since = neutral_at[axis]
            if value*sign[axis]<0 and (since is None or available-since<hold):
                out[axis] = 0
            if out[axis]:
                sign[axis] = 1 if value>0 else -1
                neutral_at[axis] = None
            elif since is None:
                neutral_at[axis] = available
        row[wire.VECTOR] = out
    return rows


def trace_for(body,j,label):
    from strategy_v2 import mini_pulse
    times,ids = wire._slots(j,label,mini_pulse)
    trace = []
    for time,raw in zip(times,ids,strict=True):
        code = int(raw)
        trace.append(dict(slot_ns=int(time), origin=(abs(code)-1)*wire.CONTROL if code else None,
                          status="ok" if code>0 else "inhibited",
                          body_mm_s_mrad_s=(body[code-1].tolist() if code>0 else [0,0])+[0]))
    return trace


def compile_dwell(body):
    """Build the same 400 schedules as phase_wire, with the gated neutral delay."""
    codes,labels,lookup = wire.sweep(body,"host")
    table = {(0,0):0}
    for i,v in enumerate(lookup):
        table.setdefault(tuple(v),i+1)
    codes.fill(wire.HOLD)
    for j,label in enumerate(labels):
        events = neutral(trace_for(body,j,label))
        schedule = hb.schedule(events,0,wire.END,j%10*MS)
        values = [table[tuple(v[wire.VECTOR][:2])] for v in events]+[0]
        used = schedule[:,1]<wire.STEPS
        codes[j,schedule[used,1]] = np.array(values,dtype=np.int32)[schedule[used,2]]
    return codes,labels,lookup


def times(body,mode):
    codes,labels,lookup = compile_dwell(body) if mode=="dwell" else wire.sweep(body,mode)
    out = []
    for j,row in enumerate(codes):
        samples = np.flatnonzero(row!=wire.HOLD)
        v = np.pad(lookup[:,0],(1,0))[row[samples]]
        # True receiver sample times, before rounding to the 5 ms physics grid.
        clock = np.arange(len(v))*10+j%10
        check(np.array_equal((clock+4)//5,samples),"MCU offset")
        neg = np.flatnonzero((clock>=300)&(v<0))
        check(len(neg)>0,"missing reversal")
        stop = neg[0]
        prior = np.flatnonzero(v[:stop]>0)
        check(len(prior)>0 and clock[prior[-1]]>=150,"no forward sample")
        count = int(stop-prior[-1]-1)
        check((v[prior[-1]+1:stop]==0).all(),"unexpected prior sign")
        out.append((count,int(clock[stop]-300)))
    return labels,np.array(out)


def report(dest,seed):
    from . import phase_run as run
    base = dest/f"diagnostic_{seed}.json"
    report = json.loads(base.read_bytes())
    check(run.spec()==json.loads((dest/"matches"/"protocol.json").read_bytes()) and
          report["protocol"]==run.runs.digest(dest/"matches"/"protocol.json"),"changed experiment")
    k = (seed,415,"return","watch","fixed")
    name = run.title(k,"nominal","stock")
    path = dest/"matches"/(name+".json.gz")
    check(report["files"][name]==run.runs.digest(path),"unverified commands")
    z = run.runs.unpack(path)
    body = np.array([s["motion"]["wire_body"][:2] for s in z["samples"]],np.int32)
    check(body[1,0]>0 and body[2,0]<0,"different reversal")
    all_times,counts = {},{}
    for mode in (*wire.MODES,"dwell"):
        labels,arr = times(body,mode)
        all_times[mode] = arr
        counts[mode] = dict(zeros={str(k):v for k,v in Counter(arr[:,0].tolist()).items()},
                            delay_min_median_max_ms=np.percentile(arr[:,1],[0,50,100]).tolist(),
                            missed_by_clock={key:int((arr[labels==key,0]==0).sum()) for key in sorted(set(labels))})
        print(mode,counts[mode],flush=True)
    delta = all_times["dwell"][:,1]-all_times["host"][:,1]
    check((delta>=0).all(),"unexpected early reversal")
    return dict(source=run.runs.digest(base),file=run.runs.digest(path),
                script=run.runs.digest(Path(__file__)),sent_frames=0,seed=seed,
                request=body.tolist(),schedules=len(labels),hold_ns=hb.TICK,uart_ns=hb.UART,table=counts,
                extra_ms={str(k):v for k,v in Counter(delta.tolist()).items()},
                results={k:arr.tolist() for k,arr in all_times.items()},clocks=labels.tolist())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path,nargs="?",default=Path(__file__).resolve().parent/"results/phase")
    parser.add_argument("--seed",type=int,default=8130000)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report(args.dest,args.seed)
    path = args.dest/f"neutral_{args.seed}.json"
    if args.save:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    check(result==json.loads(path.read_bytes()),"sampling drift")
    print(result["extra_ms"])
