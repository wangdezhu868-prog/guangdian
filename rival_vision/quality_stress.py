"""CUDA sensitivity of recorded responses. Frozen requests, no new camera decisions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import warp as wp

from hardware_v3.stop.log import check
from strategy_v2.mini_dispatch_gpu import check_resources
from . import quality_release as r, probe_dynamics as d

q,p,runs = r.q,d.p,d.runs
ANGLES = (0.,2.5,5.,7.5)
ARMS = ("parent",*r.MODES)


def angled(dx,t,degrees):
    """Tilt the existing 1.8 m/s² reversal toward us. Same 650 mm/s speed bound.

    Integrate until |v| first returns to the original speed, then coast. The
    observed trajectory is unchanged through the 500 ms exposure inclusive.
    """
    theta = math.radians(degrees)
    u = max(0.,t-p.c.TURN)
    t_acc = min(u,2*p.c.SPEED*math.cos(theta)/p.c.ACCEL)
    dist = p.c.ACCEL*t_acc*(u-.5*t_acc)
    return [dx-dist*math.sin(theta),-40.+p.c.SPEED*t-dist*math.cos(theta)]


def inputs(dest):
    summary = json.loads((dest/"release"/"summary.json").read_bytes())
    master = dest/"matches"/"finished.json"
    check(summary["parent"]==runs.digest(master) and summary["script"]==runs.digest(Path(r.__file__)),
          "release lineage")
    hashes = json.loads(master.read_bytes())["files"]
    for group,k in q.cases():
        name = runs.key(k)
        if name not in summary["table"]:
            continue
        line = summary["table"][name]
        check(line["at_ms"]<=600,"latest accepted prefix must end by 500 ms exposure")
        for mode in ARMS:
            src = mode=="parent"
            path = q.filename(dest/"matches","near",k) if src else q.filename(dest/"release",mode,k)
            check(runs.digest(path)==(hashes if src else summary["files"])[path.name],"changed commands")
            z = runs.unpack(path)
            check(z["end_reason"]=="horizon" and len(z["moving_samples"])==p.c.TICKS,"unsupported prefix")
            wire = [s["motion"]["wire_body"][:2] for s in z["moving_samples"]]
            yield name,k[2],k[1],d.STEPS,wire,dict(mode=mode,group=group,weak=k[4]=="weak",ref=line[mode])


def compute(dest=q.ROOT):
    print("available",check_resources(startup=True),flush=True)
    wp.init()
    check(wp.is_cuda_available(),"CUDA required")
    program = list(inputs(dest))
    body,other,limits = d.arrays(program)
    original = len(body)
    indices = [i for i,v in enumerate(program) if v[1]=="return"]
    dt = np.arange(1,d.STEPS+1)/200.
    for i in indices:
        check(np.allclose(other[i],[angled(program[i][2],t,0.) for t in dt],rtol=0,atol=.0001),
              "return differs at zero angle")
    index = list(range(original))
    angles = [0.]*original
    for angle in ANGLES[1:]:
        index.extend(indices)
        angles.extend([angle]*len(indices))
    body,other,limits = body[index],other[index],limits[index]
    for i in range(original,len(body)):
        other[i] = [angled(program[index[i]][2],t,angles[i]) for t in dt]
    codes,_ = d.clocks()
    shape = (len(index),len(codes),len(d.MODES))
    with wp.ScopedDevice("cuda:0"):
        args = [wp.array(a,dtype=t) for a,t in zip((codes,body,other,limits),(int,int,float,int),strict=True)]
        stats = wp.zeros((*shape,6),dtype=float)
        wp.launch(d.motion,shape,[*args,stats])
        x = stats.numpy()
    check_resources()
    check(np.isfinite(x).all(),"invalid CUDA samples")
    errors = []
    for i in range(len(body)):
        if i<original:
            meta = program[i][-1]
            ref = meta["ref"]
            row = x[i,0,int(meta["weak"])]
            check(np.allclose(row[:2],ref["dxdy"],atol=.002,rtol=0)
                  and abs(row[2]-328-ref["buffer"])<.003,"unexpected nominal motion")
        if i%7==0 or i==len(body)-1:
            h,b = i%4,(41*i)%len(codes)
            delta = np.abs(d.oracle(body[i],codes[b],other[i],d.STEPS,h)-x[i,b,h])
            check(np.max(delta[:5])<.002 and delta[5]<1.e-5,"CUDA/CPU mismatch")
            errors.append(delta)
    totals = {}
    for angle in ANGLES:
        for rival in (p.c.ARMS if angle==0 else ("return",)):
            ids = [i for i,j in enumerate(index) if angles[i]==angle and program[j][1]==rival]
            check([program[index[i]][-1]["mode"] for i in ids]==list(ARMS)*(len(ids)//4),"unpaired rows")
            for subset in ("all","held"):
                keep = [i for i in ids if subset=="all" or program[index[i]][-1]["group"]=="held"]
                key = f"{subset}_{rival}_{angle:g}"
                result = totals[key] = {}
                parent = x[keep[::4]]
                for col,arm in enumerate(ARMS):
                    values = x[keep[col::4]]
                    gap = values[:,:,:,2]-328.
                    clearance = gap>0
                    valid = clearance & (values[:,:,:,3]>281.) & (parent[:,:,:,2]>328.) & (parent[:,:,:,3]>281.)
                    goal = np.array([300.,0.])
                    gain = np.linalg.norm(parent[:,:,:,:2]-goal,axis=-1)-np.linalg.norm(values[:,:,:,:2]-goal,axis=-1)
                    result[arm] = dict(n=int(gap.size),guard=int((~clearance).sum()),worst=round(float(gap.min()),3),
                                      overlap=int((gap<=-34.).sum()),depth=int((values[:,:,:,3]<=281.).sum()),
                                      new_guard=int(((~clearance)&(parent[:,:,:,2]>328.)).sum()),
                                      valid_pairs=int(valid.sum()),delta_mm=np.round(
                                          np.percentile(gain[valid],[0,50,100]),3).tolist() if valid.any() else None)
    return dict(source=runs.digest(dest/"release"/"summary.json"),kernel=runs.digest(Path(d.__file__)),
                script=runs.digest(Path(__file__)),clock=sha256(codes.tobytes()).hexdigest(),
                gpu=wp.get_device("cuda:0").name,shape=list(shape),rollouts=int(np.prod(shape)),nominal=original,
                cpu_checks=len(errors),max_error=np.max(errors,axis=0).round(8).tolist(),totals=totals)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=q.ROOT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    report = compute(args.dest)
    file = args.dest/"release"/"stress.json"
    if args.save:
        p.c.write(file,report,False)
    check(json.loads(file.read_bytes())==report,"stress result drift")
    print(report["gpu"],report["shape"],report["cpu_checks"],report["max_error"])
    for key,v in report["totals"].items():
        if key.startswith("held"):
            print(key,[(mode,s["guard"],s["overlap"],s["worst"]) for mode,s in v.items()])
