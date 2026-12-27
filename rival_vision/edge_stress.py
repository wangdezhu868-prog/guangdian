"""CUDA actuator sensitivity at vulnerable openings. Frozen commands, no new images."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import warp as wp

from hardware_v3.stop.log import check
from strategy_v2.mini_dispatch_gpu import check_resources
from . import edge_score as score,edge_flip as flip,probe_dynamics as d

e,p,runs = score.e,score.p,score.runs
MODES = ("watch","brake","room","flip")


def code_pairs(src):
    """Encode previous and current raw MCU command indices. Hold does not update either."""
    stride = p.c.TICKS+1
    prev = np.zeros(len(src),np.int32)
    packed = np.full(src.shape,10000,np.int32)
    for j,code in enumerate(src.T):
        take = code!=10000
        cur = code[take].clip(min=0)
        check((cur<stride).all(),"index outside trajectory")
        packed[take,j] = 1+prev[take]*stride+cur
        prev[take] = cur
    return packed


def lookup(body,reset):
    seq = np.pad(body,((0,0),(1,0),(0,0)))
    out = np.where((seq[:,:,None,:]*seq[:,None,:,:]<0)&reset[:,None,None,None],0,seq[:,None,:,:])
    return out.reshape(len(body),-1,2).astype(np.int32)


def oracle_series(wire,code,reset):
    ids = code[code!=10000]
    pulses = np.array([wire[t-1] if t>0 else [0,0] for t in ids],np.int32)
    if reset:
        pulses = flip.cleared(pulses)
    times = np.full_like(code,10000)
    times[code!=10000] = np.arange(1,len(pulses)+1)
    return pulses,times


def programs(dest):
    home = dest/"matches"
    meta,hashes = score.verified(home)
    parent = json.loads((dest/"score.json").read_bytes())
    extra = json.loads((dest/"flip"/"summary.json").read_bytes())
    check(extra["source"]==runs.digest(dest/"score.json") and parent["manifest"]==runs.digest(home/"finished.json")
          and extra["script"]==runs.digest(Path(flip.__file__)),"source mismatch")
    items = []
    for group,k in e.cases():
        name = runs.key(k)
        if name not in extra["table"]:
            continue
        for mode in MODES:
            reset = mode=="flip"
            f = e.name(dest/"flip" if reset else home,mode,k)
            check(runs.digest(f)==(extra["files"] if reset else hashes)[f.name],"changed trace")
            z = runs.unpack(f)
            ref = extra["table"][name]["reset"] if reset else parent["table"][name][mode]
            items.append((name,k[2],k[1],ref["end_ms"]//5,
                          [v["motion"]["wire_body"][:2] for v in z["moving_samples"]],
                          dict(mode=mode,group=group,weak=k[4]=="weak",ref=ref)))
    return items


def compute(dest):
    print(check_resources(startup=True),flush=True)
    wp.init()
    check(wp.is_cuda_available(),"CUDA required")
    program = programs(dest)
    body,other,limits = d.arrays(program)
    applied = np.array([v[-1]["mode"]=="flip" for v in program])
    for i,(_,arm,dx,*_) in enumerate(program):
        if arm=="return":
            other[i] = [e.turn.stress.angled(dx,(j+1)/200.,5.) for j in range(d.STEPS)]
    codes,labels = d.clocks()
    codes = np.ascontiguousarray(codes[:,:d.STEPS])
    expanded = lookup(body,applied)
    schedule = code_pairs(codes)
    shape = (len(body),len(schedule),len(d.MODES))
    with wp.ScopedDevice("cuda:0"):
        args = [wp.array(x,dtype=t) for x,t in zip((schedule,expanded,other,limits),(int,int,float,int),strict=True)]
        buffer = wp.zeros((*shape,6),dtype=float)
        wp.launch(d.motion,shape,[*args,buffer])
        values = buffer.numpy()
    check_resources()
    check(np.isfinite(values).all(),"non-finite motion")
    table = {}
    errors = []
    for i,(name,rival,dx,n,wire,info) in enumerate(program):
        row,meta = values[i],info["ref"]
        nominal = row[0,int(info["weak"])]
        check(np.allclose(nominal[:2]+p.c.OWN,meta["end_xy"],atol=.002,rtol=0) and
              abs(min(float(nominal[2]),dx)-328-meta["margin"])<.003,"nominal mismatch "+name+" "+info["mode"])
        if applied[i] or i%5==0:
            j,h = (i*61)%len(codes),(i//2)%len(d.MODES)
            a,b = oracle_series(body[i],codes[j],applied[i])
            diff = np.abs(d.oracle(a,b,other[i],n,h)-row[j,h])
            check(max(diff[:5])<.002 and diff[5]<.00001,"different CPU timeline")
            errors.append(diff)
        gap = np.minimum(row[:,:,2],dx)-328.
        table.setdefault(name,{})[info["mode"]] = dict(steps=n,full=n==d.STEPS,
             guard=int((gap<=0).sum()),contact_sample=int((gap<=-34).sum()),min_gap=round(float(gap.min()),3),
             by_clock={t:int((gap[labels==t]<=0.).sum()) for t in sorted(set(labels.tolist()))},
             by_grip={t:int((gap[:,h]<=0.).sum()) for h,t in enumerate(d.MODES)},
             end_x_mm=np.round(np.percentile(row[:,:,0],[0,50,100]),3).tolist())
    return dict(source=runs.digest(dest/"flip"/"summary.json"),kernel=runs.digest(Path(d.__file__)),
        script=runs.digest(Path(__file__)),device=wp.get_device("cuda:0").name,shape=list(shape),
        clock=sha256(codes.tobytes()).hexdigest(),trajectories=int(np.prod(shape)),cpu_checks=len(errors),
        max_diff=np.round(np.max(errors,axis=0),8).tolist(),table=table)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    cli.add_argument("dest",type=Path,nargs="?",default=e.data.ROOT)
    args = cli.parse_args()
    result = compute(args.dest)
    path = args.dest/"stress.json"
    if args.save:
        p.c.write(path,result,False)
    check(json.loads(path.read_bytes())==result,"result drift")
    print(result["shape"],result["cpu_checks"],result["max_diff"])
    for k,v in result["table"].items():
        if "return" in k:
            print(k,[(m,u["guard"],u["min_gap"]) for m,u in v.items()])
