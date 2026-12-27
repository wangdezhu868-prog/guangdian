"""Paired CUDA comparison of host neutral intervals, using frozen requests.

One additional receive-time rule from phase_dwell. Neither alternative
changes firmware or stores a reverse command to send later.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import warp as wp

from . import phase_stress as base, phase_dwell as dwell

wire,d,run = base.wire,base.d,base.run
check = base.check


def summarize(old,new,labels):
    check(old.shape==new.shape and old.shape==(len(labels),len(d.MODES)) and
          np.isfinite(old).all() and np.isfinite(new).all(),"unpaired margins")

    def contrast(a,b,cut):
        return dict(n=int(a.size),host=int((a<=cut).sum()),dwell=int((b<=cut).sum()),
                    prevented=int(((a<=cut)&(b>cut)).sum()),added=int(((a>cut)&(b<=cut)).sum()))

    def tally(a,b):
        return dict(buffer=contrast(a,b,0.),overlap=contrast(a,b,-34.),
                    worst_mm=[round(float(a.min()),4),round(float(b.min()),4)])

    return dict(all=tally(old,new),
                grip={mode:tally(old[:,j],new[:,j]) for j,mode in enumerate(d.MODES)},
                clock={k:tally(old[labels==k],new[labels==k]) for k in sorted(set(labels.tolist()))})


def motion(k,steps,lookup,codes,checks):
    truth = np.empty((1,d.STEPS,2),np.float32)
    with run.e.path_context(k):
        truth[0] = np.array([base.p.c.path(k[2],k[1],j/200) for j in range(1,d.STEPS+1)])-base.p.c.OWN
    args = [wp.array(a,dtype=t) for a,t in zip((codes,lookup[None],truth,np.array([steps],np.int32)),
                                               (int,int,float,int),strict=True)]
    shape = (1,len(codes),len(d.MODES))
    stats = wp.zeros((*shape,6),dtype=float)
    wp.launch(d.motion,shape,[*args,stats])
    raw = stats.numpy()[0]
    check(np.isfinite(raw).all(),"nonfinite motion")
    for i in checks:
        for h in range(len(d.MODES)):
            delta = np.abs(d.oracle(lookup,codes[i],truth[0],steps,h)-raw[i,h])
            check(max(delta[:5])<.002 and delta[5]<.00001,"CPU mismatch")
    return np.minimum(raw[:,:,2],k[1])-328.,raw[:,:,0]


def execute(root,seed=None):
    print(base.check_resources(startup=True),flush=True)
    wp.init()
    check(wp.is_cuda_available(),"CUDA required")
    old = root/("stress.json" if seed is None else "stress_"+str(seed)+".json")
    parent = json.loads(old.read_bytes())
    check(parent["source"]==base.runs.digest(base.source_file(root,seed)) and
          parent["kernel"]==base.runs.digest(Path(d.__file__)) and
          parent["script"]==base.runs.digest(Path(base.__file__)),"unverified input")
    table = {}
    with wp.ScopedDevice("cuda:0"):
        for k,source,mode,body,ref in base.programs(root,seed):
            if (source,mode)!=("stock","host"):
                continue
            name = base.runs.key(k)
            a,labels,lookup = wire.sweep(body,"host")
            b,l2,look2 = dwell.compile_dwell(body)
            check(np.array_equal(labels,l2) and np.array_equal(lookup,look2) and
                  np.array_equal(a==wire.HOLD,b==wire.HOLD),"different UART schedules")
            # Aliased indices can refer to identical vectors. Compare actual samples.
            table0 = np.pad(lookup,((1,0),(0,0)))
            def decode(codes):
                return table0[np.where(codes==wire.HOLD,0,codes)]
            diff = np.any(decode(a)!=decode(b),axis=(1,2))
            checks = [0,137,399]
            if np.any(diff):
                checks.append(int(np.flatnonzero(diff)[0]))
            n = ref["end_ms"]//5
            m0,x0 = motion(k,n,lookup,a,checks)
            m1,x1 = motion(k,n,lookup,b,checks)
            check(np.array_equal(m0[~diff],m1[~diff]) and np.array_equal(x0[~diff],x1[~diff]),
                  "divergence without changed command")
            refstats = parent["table"][name]["stock"]["host"]
            report = summarize(m0,m1,labels)
            summary = report["all"]
            check(refstats["guard"]==summary["buffer"]["host"] and
                  refstats["overlap"]==summary["overlap"]["host"],"changed paired baseline")
            report.update(checks=2*len(checks)*len(d.MODES),end_ms=n*5,
                          modified_clocks=int(diff.sum()),changed_margin=int((m0!=m1).sum()),
                          sampled_zeros=base.zero_counts(b,lookup,np.ones(len(b),bool)),
                          advance_delta_min_max_mm=[round(float(f(x1-x0)),4) for f in (np.min,np.max)],
                          changed=[dict(index=int(j),label=str(labels[j]),
                                        host_mm=[round(float(v),5) for v in m0[j]],
                                        dwell_mm=[round(float(v),5) for v in m1[j]])
                                   for j in np.flatnonzero(diff)])
            table[name] = report
            print(name,report["modified_clocks"],summary,report["sampled_zeros"],flush=True)
    base.check_resources()
    check(len(table)==(2 if seed is not None else 4),"missing request pair")
    return dict(device=wp.get_device("cuda:0").name,source=base.runs.digest(old),
                script=sha256(Path(__file__).read_bytes()).hexdigest(),
                dwell=base.runs.digest(Path(dwell.__file__)),modes=list(d.MODES),
                trajectories=len(table)*2*400*len(d.MODES),sent_frames=0,
                cpu_checks=sum(r["checks"] for r in table.values()),table=table)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--seed",type=int,choices=[k for k,_ in run.STARTS])
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    data = execute(run.ROOT,args.seed)
    dest = run.ROOT/("delay.json" if args.seed is None else f"delay_{args.seed}.json")
    if args.save:
        base.p.c.write(dest,data,False)
    check(data==json.loads(dest.read_bytes()),"changed intervention")
    print(data["trajectories"],data["cpu_checks"])
