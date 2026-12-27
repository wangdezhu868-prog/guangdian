"""Deterministic synthetic raw-packet generator. No GPIO, USB, motors or inference runs."""
from __future__ import annotations
import argparse
from pathlib import Path
from random import Random
from .reader import Reader,CHANNELS,level
from .pico_main import encode
from .calibrate import fit,certify,save,single
from .capture import feed,schedule
from .history import History

UID=b"TOUCH001"
EPOCH=865432100000
TICK=10_000_000


def synthetic(mode="observe",channel=0,*,cycles=6,delay=0,seed=55,
              noise=4.,motion=None,problem=None,stationary_fraction=None):
    rng=Random(seed+channel)
    start=EPOCH+2_000_000_000
    end,windows,_=schedule(start,mode,1.5+cycles*.8)
    events=[]
    truth=[]
    if mode=="latency":
        for k in range(cycles):
            a=start+501_000_000+k*800_000_000
            truth.append((a,0))
            truth.append((a+360_000_000,1))
            events.extend(dict(kind="foil",ns=t,level=value) for t,value in truth[-2:])
    for seq in range(int((end-EPOCH)/TICK)+8):
        t=EPOCH+seq*TICK
        # 32 bit timer wraps during the recordings. GPIO remains in host ns.
        tick=(0xfff50000+round(seq*10000.4))&0xffffffff
        if seq==0 or level(seq)!=level(seq-1):
            if not(problem=="lost_edge" and seq>=200):
                events.append(dict(kind="sync",ns=t+22_000,level=level(seq)))
        x=[0.]*8
        if mode=="single":
            w=windows[1]
            if stationary_fraction is not None: x[channel]=stationary_fraction
            elif w["start_ns"]-500_000_000<=t<w["end_ns"]+50_000_000: x[channel]=1.
        elif mode=="fit":
            for i,w in enumerate(windows[1:-1]):
                if w["start_ns"]-500_000_000<=t<w["end_ns"]+50_000_000:
                    x[i]=1.
                    if problem=="cross": x[(i+1)%8]=.35
        elif mode=="latency":
            for mark,value in truth:
                if mark+delay*1_000_000<=t: x[channel]=1.-value
        elif motion: x=motion((t-start)/1.e9)
        dark=[round(3560+rng.gauss(0.,noise)) for _ in range(8)]
        lit=[round(dark[i]-(1300+67*i)*(1.-.78*x[i])+rng.gauss(0.,noise)) for i in range(8)]
        if t>=start+1_000_000_000:
            if problem=="cable": dark[channel]=4095
            if problem=="no_light": lit[channel]=dark[channel]
            if problem=="ambient": dark[channel]=2490
            if problem=="saturated": lit[channel]=15
            if problem=="dropped" and seq%7==1: continue
        line=encode(UID,seq,tick,2180,level(seq),dark,lit)
        if problem=="crc" and t>=start+1_000_000_000:
            line=line[:25]+("2" if line[25]!="2" else "9")+line[26:]
        lag=rng.randint(3400,6700)*1000
        if problem=="late_usb" and t>=start+1_000_000_000: lag+=65_000_000
        events.append(dict(kind="packet",ns=t+lag,line=line))
    events.sort(key=lambda e:e["ns"])
    return dict(schema=1,clock="CLOCK_BOOTTIME",source="synthetic",setup="SIM01",mode=mode,
             start_ns=start,end_ns=end,windows=windows,channel=channel,events=events,complete=True,
             stationary=stationary_fraction is not None)


def sequence(t):
    active=[0.]*8
    if .5<=t<1.: active[0]=.45
    if .85<=t<1.4: active[3]=.9
    if 1.8<=t<2.4: active[5]=1.
    if 2.8<=t<3.4: active[7]=.7
    return active


def grade(log,cfg,profile=sequence):
    reader=Reader(cfg,source="synthetic")
    total=valid=correct=fp=fn=bad=0
    for event in log["events"]:
        out=feed(reader,event)
        if out is None or not log["start_ns"]<=event["ns"]<=log["end_ns"]: continue
        total+=1
        if event["ns"]>=log["start_ns"]+1_200_000_000 and not out["valid"]: bad+=1
        if not out["valid"]: continue
        valid+=1
        x=profile((out["faces"][0]["sample_ns"]-log["start_ns"])/1.e9)
        truth=[max(x[2*j:2*j+2])>.05 for j in range(4)]
        if out["pressed"]==truth: correct+=1
        fp+=sum(p and not q for p,q in zip(out["pressed"],truth))
        fn+=sum(q and not p for p,q in zip(out["pressed"],truth))
    return dict(packets=total,all_faces_valid=valid,correct_vector=correct,fp_faces=fp,
                missed_faces=fn,unknown_after_1p2s=bad)


def policy_sampling(cfg):
    # Ten distinct sample offsets versus 100 Hz, fifteen 150 ms controller
    # offsets. Replay the entire wire path at each width and offset.
    results=[]
    for width_ms in (5,10,15,20,30,60,100,150):
        instantaneous=history=unsupported=0
        for ms in range(10):
            a=1.+ms*.001
            def contact(t): return [.65 if a<=t<a+width_ms*.001 else 0.]+[0.]*7
            log=synthetic(motion=contact,cycles=2)
            r=Reader(cfg,source="synthetic")
            h=History()
            events=iter(log["events"])
            e=next(events)
            snapshots=[False]*15
            edges=[False]*15
            incomplete=[False]*15
            # Interleave 15 distinct policy phases in one online replay.
            for k in range(75):
                t=log["start_ns"]+800_000_000+k*10_000_000
                while e["ns"]<=t:
                    state=feed(r,e)
                    if state is not None:h.push(state)
                    e=next(events)
                audit=h.between(t-150_000_000,t)
                if not audit["complete"]: incomplete[k%15]=True
                if any(x["pressed"] for x in audit["events"]):edges[k%15]=True
                if r.snapshot(t)["pressed"][0] is True:snapshots[k%15]=True
            instantaneous+=sum(snapshots)
            history+=sum(edges)
            unsupported+=sum(incomplete)
        results.append(dict(width_ms=width_ms,phase_count=150,instantaneous=instantaneous,
                            recent_press=history,unsupported=unsupported))
    return results


def run(folder=None):
    def keep(name,obj):
        if folder is not None: save(Path(folder)/(name+".json"),obj)
        return obj
    c=keep("bench",fit(keep("fit",synthetic("fit"))))
    trials=[keep("L"+str(i),synthetic("latency",i,delay=i+4)) for i in range(8)]
    timed=keep("timed",certify(c,trials))
    normal=keep("observe",synthetic(motion=sequence))
    faults={name:grade(synthetic(problem=name,motion=sequence),timed)
              for name in ("crc","cable","no_light","saturated","ambient","late_usb","dropped","lost_edge")}
    sensitivity={}
    for displacement in (.10,.20,.29,.31,.45,.90):
        def trial(t): return [displacement if .5<=t<1.5 else 0.]+[0.]*7
        sensitivity[str(displacement)]=grade(synthetic(motion=trial),timed,trial)
    return dict(source="synthetic",assumptions="100 Hz, generated ADC light loss, no physical load or speed claim",
             channels=list(CHANNELS),timing=timed["timing"],normal=grade(normal,timed),
             one_head=single(keep("single",synthetic("single",1))),policy_sampling=policy_sampling(timed),
             faults=faults,sensitivity_by_fraction_of_rest_to_stop_light_loss=sensitivity)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--keep",type=Path)
    a=p.parse_args()
    if a.keep: a.keep.mkdir(parents=True,exist_ok=False)
    summary=run(a.keep)
    print(summary["normal"])
    save(a.out,summary)
