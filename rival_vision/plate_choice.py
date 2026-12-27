"""Offline finite shooting for a signed push, using the first rear observations only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from hardware_v3.stop.log import check
from . import moving_clock as mc, plate_net as net, push_memory as memory
from .contact_view_scene import LAYOUTS, PROBES, CHECK, MU, sim

LANES=(0,-2,2,-4,4,-6,6,-8,8)
TICKS=36
ORIGIN=(1500.,1000.)
HERE=net.ROOT.parent
OUT=net.ROOT/"choice.json"


def controls(lane):
    """One blank decision, a lateral pulse, stop, 24 forward-to-red ticks and dwell."""
    check(lane in LANES,"unknown pulse")
    motion=mc.ClockMotion(.30,"ready")
    targets=[]
    for i in range(TICKS):
        x=y=0.
        if 1<=i<=abs(lane):
            y=.30 if lane>0 else -.30
        elif abs(lane)+2<=i<abs(lane)+26:
            x=-.30
        cmd=dict(action="attack" if x or y else "stop",vx_m_s=x,vy_m_s=y)
        packet,_=motion.advance(cmd,i)
        targets.extend(packet["field_targets_mm_s"])
    return np.repeat(np.array(targets)*.001,2,axis=0)


def rollout(model,xy,labels,targets):
    """No opponent attack or lane changes. Every disk remains free to roll, leave or re-enter."""
    n=len(labels)
    check(len(xy)==n and 0<=n<=32 and np.isfinite(xy).all(),"bad first frame")
    d=sim.mj.MjData(model)
    d.qpos[:4]=(*(.001*np.array(ORIGIN)),2.85,.2)
    positions=d.qpos[4:].reshape(32,3)[:,:2]
    positions[:n]=np.asarray(xy).reshape(n,2)*.001
    positions[n:,0]=5.+np.arange(32-n)*.1
    positions[n:,1]=1.
    sim.mj.mj_forward(model,d)
    start_contacts=d.ncon
    for target in targets:
        sim.apply_floor(model,d,MU)
        err=target-d.qvel[:2]
        d.qfrc_applied[:2]=model.body_mass[1]*err*min(1/.035,1.8/max(np.linalg.norm(err),1.e-8))
        sim.mj.mj_step(model,d)
    check(np.isfinite(d.qpos).all() and abs(d.time-TICKS*.15)<1.e-8,"incomplete physics")
    entered=[j for j,(x,y) in enumerate(positions[:n]) if sim.inside(x,y)]
    values=[net.pf.signed(labels[j]) for j in entered]
    known=sum(v for v in values if v is not None)
    unknown=values.count(None)
    return dict(entered=entered,known=known,unknown=unknown,lower=known-unknown*max(net.pf.VALUES.values()),
                start_contacts=start_contacts,end_mm=(d.qpos[:2]*1000).round(2).tolist())


def choose(predicted):
    # No-op is worth zero in these initially empty goals. Ties favour the shortest pulse.
    by={}
    for key in ("known","lower"):
        best=max(LANES,key=lambda i:predicted[str(i)][key])
        by[key]=str(best) if predicted[str(best)][key]>0 else "pass"
    return by


def predict(model,actions,packet):
    check(packet["ms"]==50 and all(h["view"]=="rear" for h in packet["pieces"]),"unexpected camera")
    xy=memory.points(packet["pieces"])
    kinds=[h["team"]+"_"+h["kind"] for h in packet["pieces"]]
    trials={str(i):rollout(model,xy,kinds,actions[i]) for i in LANES}
    return trials,choose(trials)


def sources():
    yield "center",HERE/"consumption/contact_red.json"
    for group,layouts in (("logs",LAYOUTS[1:]),("probes",PROBES),("check",CHECK)):
        for name in layouts:
            yield name,HERE/"push_trials"/group/(name+".json")


def report():
    model=sim.field()
    actions={i:controls(i) for i in LANES}
    results={}
    for name,path in sources():
        raw=path.read_bytes()
        d=json.loads(raw)
        check(d.get("layout","center")==name and d["mu"]==MU and
              d["record"]["moving_samples"][0]["motion"]["end_mm"]==list(ORIGIN),"changed fixture")
        trials,decisions=predict(model,actions,d["packets"][0])
        # The reference labels/poses are used only after the candidate is frozen.
        ref=d["reference"]
        actual={str(i):rollout(model,ref["initial_mm"],ref["labels"],actions[i]) for i in LANES}
        check(all(not q["start_contacts"] and not q["unknown"] for q in actual.values()),"invalid reference")
        points={k:v["known"] for k,v in actual.items()}
        points["pass"]=0
        earned=dict(straight=points["0"],**{k:points[v] for k,v in decisions.items()},oracle=max(points.values()))
        results[name]=dict(sha256=sha256(raw).hexdigest(),estimated=trials,choice=decisions,
                           scored=actual,earned=earned,detected=len(d["packets"][0]["pieces"]))
    totals={key:sum(v["earned"][key] for v in results.values())
            for key in ("straight","known","lower","oracle")}
    return dict(ticks=TICKS,mu=MU,source="synthetic",sent_frames=0,totals=totals,cases=results)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    output=report()
    if args.save:
        net.loop.cv.write(OUT,output)
    check(json.loads(OUT.read_bytes())==output,"trial changed")
    for k,c in output["cases"].items():
        print(k,c["choice"],c["earned"])
    print(output["totals"])
