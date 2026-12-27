"""Fresh pixels with reassigned labels and perturbed geometry, same 9 actions for all methods."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from time import perf_counter_ns

import cv2
import numpy as np
from hardware_v3.stop.log import check
from . import plate_choice as p, plate_lookup as lookup, closed_loop, paired_fix
from .contact_view_scene import ContactScene

SEED=9107423
REPEATS=4
ROOT=p.net.ROOT/"shuffle"


def layouts():
    rng=np.random.default_rng(SEED)
    for name,path in p.sources():
        ref=json.loads(path.read_bytes())["reference"]
        old=np.asarray(ref["initial_mm"])
        for i in range(REPEATS):
            positions=(old-old.mean(0))*rng.uniform(1.,1.035,2)+old.mean(0)+rng.uniform(-12.,12.,2)
            positions=positions[rng.permutation(len(old))]
            yield name+"_"+str(i),positions.tolist()


def observe(world,maps,stack,xy):
    # Moving the disk positions in the fixed texture order reassigns every glyph.
    state=dict(own_mm=list(p.ORIGIN),rival_mm=world.rival(.05),xy_mm=xy,yaw_rad=[0.]*len(xy))
    raw=world.draw(state,.05)
    frames={k:(.05,cv2.remap(im,*maps[k],cv2.INTER_LINEAR)) for k,im in raw.items()}
    stack.reset()
    trace,weights=[],{}
    with ExitStack() as scope:
        paired_fix.observe_stack(stack,trace,weights,scope)
        packet=stack.infer(frames,lambda t:(*p.ORIGIN,0.))[1]
    pieces=[dict(x=float(h["x"]),y=float(h["y"]),team=h["team"],kind=h["kind"],view=h["view"])
            for h in packet["pieces"]]
    check(len(trace)==2 and round(1000*packet["time_s"])==50,"unexpected exposure")
    return dict(packet=dict(ms=50,pieces=pieces),trace=trace,weights=weights)


def camera():
    cv2.setNumThreads(1)
    world=ContactScene("center")
    profiles={k:lens["profile"] for k,lens in world.rig[0].items()}
    return world,*closed_loop.camera_stack(dict(profiles=profiles,source="synthetic"),*world.rig,False)


def evaluate(apparatus,xy,bank,model,actions):
    data=observe(*apparatus,xy)
    packet=data["packet"]
    data["lookup"]=lookup.query(bank,packet["pieces"])
    est,choice=p.predict(model,actions,packet)
    data.update(estimated=est,choice=choice)
    # The label list belongs to the judge alone. It is never available to the two planners.
    labels=apparatus[0].labels
    truth={str(k):p.rollout(model,xy,labels,actions[k]) for k in p.LANES}
    data.update(scored=truth,labels=labels,xy=xy)
    return data


def score(d,xy,bank):
    check(d["xy"]==xy and len(xy)==len(d["labels"])==14,"wrong reference")
    q=lookup.query(bank,d["packet"]["pieces"])
    check(q==d["lookup"] and p.choose(d["estimated"])==d["choice"],"selection changed")
    points={"pass":0}
    for lane in p.LANES:
        key=str(lane)
        r=d["scored"][key]
        check(not r["start_contacts"] and not r["unknown"] and
              r["known"]==sum(p.net.pf.signed(d["labels"][i]) for i in r["entered"]),"invalid reference")
        points[key]=r["known"]
    return dict(straight=points["0"],pulse4=points["-4"],lookup=points[q["lane"]],
                known=points[d["choice"]["known"]],lower=points[d["choice"]["lower"]],oracle=max(points.values()))


def report(folder=ROOT,generate=False,resume=False,pixels=False):
    check(not resume or generate,"resume requires generation")
    dest=folder/"summary.json"
    if generate:
        check(folder.exists()==resume and not dest.exists(),"expected new folder")
    bank=lookup.library()
    apparatus=camera() if generate or pixels else None
    if generate:
        model=p.sim.field()
        actions={k:p.controls(k) for k in p.LANES}
    cases={}
    weights=None
    for name,xy in layouts():
        path=folder/(name+".json")
        if generate and not path.exists():
            d=evaluate(apparatus,xy,bank,model,actions)
            score(d,xy,bank)
            p.net.loop.cv.write(path,d,compact=True)
        raw=path.read_bytes()
        d=json.loads(raw)
        if pixels:
            check(all(d[k]==v for k,v in observe(*apparatus,xy).items()),"image inference changed")
        weights=weights or d["weights"]
        check(weights==d["weights"],"weights changed")
        cases[name]=dict(sha256=sha256(raw).hexdigest(),earned=score(d,xy,bank))
        if generate and len(cases)%REPEATS==0:
            print(name,len(cases),flush=True)
    totals={}
    for k in next(iter(cases.values()))["earned"]:
        values=np.asarray([r["earned"][k] for r in cases.values()])
        baseline=np.asarray([r["earned"]["straight"] for r in cases.values()])
        totals[k]=dict(total=int(values.sum()),positive=int(sum(values>0)),negative=int(sum(values<0)),
                       better=int(sum(values>baseline)),worse=int(sum(values<baseline)))
    out=dict(source="synthetic",sent_frames=0,seed=SEED,repeats=REPEATS,weights=weights,totals=totals,cases=cases)
    if generate:
        p.net.loop.cv.write(dest,out)
    check(out==json.loads(dest.read_bytes()),"different shuffle scores")
    return out


def timing(folder):
    bank=lookup.library()
    samples=[json.loads((folder/(name+".json")).read_bytes())["packet"]["pieces"] for name,_ in layouts()]
    dt=[]
    for _ in range(20):
        for pieces in samples:
            t=perf_counter_ns()
            lookup.query(bank,pieces)
            dt.append((perf_counter_ns()-t)*1.e-6)
    print("lookup only ms",len(dt),np.percentile(dt,[50,95,100]))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=p.Path,default=ROOT)
    cli.add_argument("--generate",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cli.add_argument("--pixels",action="store_true")
    cli.add_argument("--time",action="store_true")
    args=vars(cli.parse_args())
    timed=args.pop("time")
    print(report(**args)["totals"])
    if timed:
        timing(args["folder"])
