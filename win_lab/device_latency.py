"""Measure one car's sensor-message-to-command latency, including GPU synchronization."""
import argparse
import json
import time
from pathlib import Path

import warp as wp

from win_lab.live_device import DEFAULT_MODEL, LivePolicy


def percentile_pair(times, device):
    # Warp's radix-sort reserves a second half of the arrays as workspace.
    n = len(times)
    keys = wp.array(times+[0.]*n,dtype=float,device=device)
    indexes = wp.zeros(2*n,dtype=int,device=device)
    wp.utils.radix_sort_pairs(keys,indexes,n)
    ordered = keys.numpy()
    return {"p50_ms":float(ordered[(n-1)//2]),"p95_ms":float(ordered[(95*n+99)//100-1])}


def measure(model,repeats):
    source = Path(__file__).resolve().parents[1]/"vision_net"/"sample_plan_input.json"
    packet = json.loads(source.read_text(encoding="utf8"))
    bots = {n:LivePolicy("red",model) for n in (0,8,32)}
    samples = {n:dict(packet,pieces=packet["pieces"][:n]) for n in bots}
    times = {n:[] for n in bots}
    for i in range(repeats+4):
        for n,bot in bots.items():
            bot.reset()
            wp.synchronize_device(bot.device)
            start=time.perf_counter_ns()
            bot.command(samples[n],own_xy=(1250,1250),elapsed_s=20.)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if i>=4:
                times[n].append(elapsed)
    return dict(device=bots[32].device.name,policy=bots[32].name,repeats_each=repeats,
                units="ms",clock="host wall clock, through synchronous transfer of command and expert",
                workload="cached camera packets; force a new plan every call; no image inference",
                control_period_ms=150,tracks={str(n):percentile_pair(v,bots[n].device) for n,v in times.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    p.add_argument("--repeats",type=int,default=48)
    p.add_argument("--out",type=Path,default=DEFAULT_MODEL.with_name("control_latency.json"))
    args=p.parse_args()
    if args.repeats<1:
        p.error("repeats must be positive")
    report=measure(args.model,args.repeats)
    args.out.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))
