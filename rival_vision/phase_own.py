"""Paired CUDA host/dwell stress on host's own nominal requests. Offline only.

Keep the host recording's cutoff and opposing path. No new camera decisions
are generated if an alternative clock moves the simulated vehicle.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import warp as wp

from . import phase_delay as delay

base, wire, dwell = delay.base, delay.wire, delay.dwell
run, d, check = delay.run, delay.d, delay.check
digest = base.runs.digest
OUT = run.ROOT/"own.json"


def changed(a, b, lookup):
    """A duplicate lookup index is not a change to the MCU target."""
    check(a.shape == b.shape and np.array_equal(a == wire.HOLD, b == wire.HOLD),
          "different MCU clocks")
    table = np.pad(lookup, ((1,0),(0,0)))
    def decode(codes):
        return table[np.where(codes == wire.HOLD, 0, codes)]
    return np.any(decode(a) != decode(b), axis=(1,2))


def verify_host(report, old):
    group = report["all"]
    check(group["buffer"]["n"] == 400*len(d.MODES) and
          group["buffer"]["host"] == old["guard"] and
          group["overlap"]["host"] == old["overlap"] and
          report["end_ms"] == old["steps"]*5 and
          report["host_zeros"] == old["all_clocks"] and
          report["host_nominal_mm"] == old["nominal"] and
          report["host_worst_mm"] == old["worst"] and
          all({k:v["buffer"]["host"] for k,v in report[key].items()} == old[original]
              for key,original in (("clock","clocks"),("grip","grips"))),
          "changed host replay")


def pair(k, body, ref, old):
    a, labels, lookup = wire.sweep(body, "host")
    b, other, alt = dwell.compile_dwell(body)
    n = ref["end_ms"]//5
    check(n*5 == ref["end_ms"] and a.shape == (400,d.STEPS) and
          np.array_equal(labels,other) and np.array_equal(lookup,alt), "unpaired schedules")
    diff = changed(a[:,:n], b[:,:n], lookup)
    checks = sorted({0,137,399} | ({int(np.flatnonzero(diff)[0])} if diff.any() else set()))
    m0,x0 = delay.motion(k,n,lookup,a,checks)
    m1,x1 = delay.motion(k,n,lookup,b,checks)
    check(np.array_equal(m0[~diff],m1[~diff]) and np.array_equal(x0[~diff],x1[~diff]),
          "divergence without changed sample")
    check(abs(float(m0[0,0])-ref["margin"]) < .003 and
          abs(float(x0[0,0])+base.p.c.OWN[0]-ref["final_xy"][0]) < .003,
          "nominal host trajectory drift")
    report = delay.summarize(m0,m1,labels)
    mask = np.ones(len(labels),bool)
    report.update(request_mm_s=body.tolist(), checks=2*len(checks)*len(d.MODES),
                  checked_clocks=checks, end_ms=n*5, modified_clocks=int(diff.sum()),
                  changed_margin=int((m0!=m1).sum()), host_nominal_mm=round(float(m0[0,0]),3),
                  host_worst_mm=round(float(m0.min()),3), host_zeros=base.zero_counts(a,lookup,mask),
                  sampled_zeros=base.zero_counts(b,lookup,mask),
                  advance_delta_min_max_mm=[round(float(f(x1-x0)),4) for f in (np.min,np.max)],
                  changed=[dict(index=int(i),label=str(labels[i]),
                                host_mm=[round(float(v),5) for v in m0[i]],
                                dwell_mm=[round(float(v),5) for v in m1[i]])
                           for i in np.flatnonzero(diff)])
    verify_host(report,old)
    return report


def execute(root):
    print(base.check_resources(startup=True), flush=True)
    wp.init()
    check(wp.is_cuda_available(), "CUDA required")
    parent = root/"stress.json"
    old = json.loads(parent.read_bytes())
    check(old["source"] == digest(base.source_file(root,None)) and
          old["kernel"] == digest(Path(d.__file__)) and old["script"] == digest(Path(base.__file__)),
          "unverified input")
    table = {}
    with wp.ScopedDevice("cuda:0"):
        for k,source,mode,body,ref in base.programs(root):
            if (source,mode) != ("host","host"):
                continue
            key = base.runs.key(k)
            check(key not in table, "duplicate host case")
            item = table[key] = pair(k,body,ref,old["table"][key]["host"]["host"])
            print(key,item["modified_clocks"],item["all"],flush=True)
    base.check_resources()
    check(set(table) == {base.runs.key((seed,dx,arm,"watch","fixed"))
                         for seed,dx in run.STARTS for arm in ("continue","return")}, "missing host pair")
    return dict(device=wp.get_device("cuda:0").name, source=digest(parent), score=old["source"],
                script=digest(Path(__file__)), delay=digest(Path(delay.__file__)),
                dwell=digest(Path(dwell.__file__)), modes=list(d.MODES), sent_frames=0,
                request_source="host", scope="frozen_nominal_requests",
                trajectories=len(table)*2*400*len(d.MODES),
                cpu_checks=sum(r["checks"] for r in table.values()),table=table)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    data = execute(run.ROOT)
    if args.save:
        base.p.c.write(OUT,data,False)
    check(data == json.loads(OUT.read_bytes()), "host comparison changed")
    print(data["trajectories"],data["cpu_checks"])
