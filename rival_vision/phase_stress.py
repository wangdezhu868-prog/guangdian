"""Stress a frozen set of issued decisions with different UART programs on CUDA."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
import warp as wp

from hardware_v3.stop.log import check
from strategy_v2.mini_dispatch_gpu import check_resources
from . import phase_run as run, phase_wire as wire, probe_dynamics as d

p, runs = run.p, run.runs


def source_file(dest,seed):
    return dest/(f"diagnostic_{seed}.json" if seed is not None else "score.json")


def programs(dest,seed=None):
    score = json.loads(source_file(dest,seed).read_bytes())
    check(score["protocol"]==runs.digest(dest/"matches"/"protocol.json"),"wrong manifest")
    check(run.spec()==json.loads((dest/"matches"/"protocol.json").read_bytes()),"changed inputs")
    for group,k,c,source in run.design():
        if group!="pair" or c!="nominal" or source not in wire.MODES:
            continue
        if seed is not None and k[0]!=seed:
            continue
        name = run.title(k,c,source)
        path = dest/"matches"/(name+".json.gz")
        check(score["files"][name]==runs.digest(path),"changed recording")
        z = runs.unpack(path)
        ref = score["table"][name] if seed is None else score["table"][c][source][k[2]]
        check(0<ref["end_ms"]<=1950 and ref["room"][0]==300
              and z["key"]==list(k) and z["mode"]==source,"different reversal")
        body = np.zeros((wire.N,2),np.int32)
        body[:len(z["samples"])] = [s["motion"]["wire_body"][:2] for s in z["samples"]]
        for mode in wire.MODES if source=="stock" else (source,):
            yield k, source, mode, body, ref


def zero_counts(codes,lookup,mask):
    """Number of sampled zero targets before the first negative X sample."""
    sample = np.pad(lookup[:,0],(1,0))
    counts = Counter()
    for row in codes[mask,60:120]:
        x = sample[row[row!=wire.HOLD]]
        neg = np.flatnonzero(x<0)
        count = str(int((x[:neg[0]]==0).sum())) if len(neg) else "no_negative"
        counts[count] += 1
    return dict(counts)


def sample_plan(dest,seed=None):
    """Host-side schedules only. Does not run or estimate vehicle dynamics."""
    table = {}
    for k,source,mode,body,ref in programs(dest,seed):
        codes,labels,lookup = wire.sweep(body,mode)
        frozen = {}
        for kind in sorted(set(labels.tolist())):
            mask = labels==kind
            frozen[kind] = zero_counts(codes,lookup,mask)
            check(sum(frozen[kind].values())==80,"incomplete grid")
        if source==mode:
            nominal = zero_counts(codes,lookup,np.arange(len(labels))==0)
            check(nominal=={str(ref["reversal"]["zero_samples"]):1},"recording and compiler disagree")
        table.setdefault(runs.key(k),{}).setdefault(source,{})[mode] = frozen
        if source=="stock" and k[2]=="return":
            print(k[0],mode,frozen,flush=True)
    return dict(source=runs.digest(source_file(dest,seed)),script=runs.digest(Path(__file__)),
                trajectories=0,table=table)


def compute(dest,seed=None):
    print(check_resources(startup=True),flush=True)
    wp.init()
    check(wp.is_cuda_available(),"requires an idle local CUDA device")
    table,errors = {},[]
    with wp.ScopedDevice("cuda:0"):
        for k,source,mode,body,ref in programs(dest,seed):
            codes,labels,lookup = wire.sweep(body,mode)
            truth = np.empty((1,d.STEPS,2),np.float32)
            with run.e.path_context(k):
                truth[0] = np.array([p.c.path(k[2],k[1],j/200) for j in range(1,d.STEPS+1)])-p.c.OWN
            steps = ref["end_ms"]//5
            horizon = np.array([steps],np.int32)
            arrays = [wp.array(x,dtype=t) for x,t in zip((codes,lookup[None],truth,horizon),
                                                        (int,int,float,int),strict=True)]
            shape = (1,len(codes),len(d.MODES))
            stats = wp.zeros((*shape,6),dtype=float)
            wp.launch(d.motion,shape,[*arrays,stats])
            rows = stats.numpy()[0]
            check(np.isfinite(rows).all(), "non-finite trajectory")
            # A nominal full closed loop exists for this exact request source.
            if mode==source:
                check(np.allclose(rows[0,0,:2]+p.c.OWN,ref["final_xy"],atol=.003,rtol=0)
                      and abs(float(rows[0,0,2])-328-ref["margin"])<.003,"nominal mismatch")
            for j,h in ((0,0),(int((len(errors)*37+61)%400),len(errors)%4)):
                delta = np.abs(d.oracle(lookup,codes[j],truth[0],steps,h)-rows[j,h])
                check(max(delta[:5])<.002 and delta[5]<.00001,"different CPU trajectory")
                errors.append(delta)
            margin = np.minimum(rows[:,:,2],k[1])-328.
            kinds = sorted(set(labels.tolist()))
            rec = dict(steps=steps,guard=int((margin<=0).sum()),overlap=int((margin<=-34).sum()),
                       worst=round(float(margin.min()),3),nominal=round(float(margin[0,0]),3),
                       counts=zero_counts(codes,lookup,labels=="zero"),
                       all_clocks=zero_counts(codes,lookup,np.ones(len(codes),bool)),
                       clocks={s:int((margin[labels==s]<=0).sum()) for s in kinds},
                       grips={s:int((margin[:,h]<=0).sum()) for h,s in enumerate(d.MODES)})
            table.setdefault(runs.key(k),{}).setdefault(source,{})[mode] = rec
            print(k[0],k[2],source,mode,rec["guard"],rec["counts"],flush=True)
    check_resources()
    n = sum(len(modes) for arm in table.values() for modes in arm.values())
    return dict(source=runs.digest(source_file(dest,seed)),script=runs.digest(Path(__file__)),
                kernel=runs.digest(Path(d.__file__)),device=wp.get_device("cuda:0").name,
                trajectories=n*400*len(d.MODES),cpu_checks=len(errors),
                max_diff=np.max(errors,axis=0).round(8).tolist(),table=table)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=run.ROOT)
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--seed",type=int,choices=[s for s,_ in run.STARTS])
    cli.add_argument("--sampling",action="store_true",help="compile MCU samples only, no vehicle dynamics")
    args = cli.parse_args()
    obj = (sample_plan if args.sampling else compute)(args.dest,args.seed)
    stem = "sampling" if args.sampling else "stress"
    path = args.dest/(stem+(f"_{args.seed}" if args.seed is not None else "")+".json")
    if args.save:
        p.c.write(path,obj,False)
    check(json.loads(path.read_bytes())==obj,"sensitivity drift")
    if not args.sampling:
        print(obj["trajectories"],obj["cpu_checks"],obj["max_diff"])
