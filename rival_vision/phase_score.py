"""Offline reconstruction and metrics. Truth labels are produced after the decisions."""
from hashlib import sha256
import math

import numpy as np
from hardware_v3.rival.tracker import RivalTracker
from hardware_v3.stop.log import check
from . import phase_loop as lab, edge_signal

p, m, gate, when = lab.p, lab.m, lab.gate, lab.when
END = lab.TICKS*150


def audit_frames(z,world,car,pixels):
    phase = lab.CLOCKS[z["clock"]][0]
    stop = z["end_ms"]
    expected = [t for t in range(phase,phase+150*(lab.TICKS-2)+1,50) if t+10<=stop]
    check([v["ms"] for v in z["packets"]]==expected, "lost or duplicated image")
    _,planes,centers = world.rig
    tracker = RivalTracker(planes,centers=centers,min_score=p.THRESHOLD,sigma_accel=4500.)
    trend = edge_signal.Trend()
    sides = {v["ms"]:v for v in z["trace"]["edge_shadow"]["events"]}
    check(len(sides)==len(z["trace"]["edge_shadow"]["events"]), "repeated side evidence")
    fixes = {}
    for a in z["packets"]:
        t = a["ms"]
        offset = (t-phase)%150
        paired = offset==0
        done = t+{0:85,50:55,100:25}[offset]
        check(a["pair"]==paired and a["ready"]==done and car.history[t//5]==a["pose"],"wrong frame pose or time")
        if pixels:
            images = world.frames(a["pose"],t/1000)
            for camera,image in images.items():
                check(sha256(image.tobytes()).hexdigest()==a[camera+"_hash"],"pixel mismatch")
        if done<=stop:
            rows = []
            for name in (("front","rear") if paired else ("front",)):
                det = a[name+"_rows"]
                check(lab.fingerprint(det)==a[name+"_pred"] and len(det)<=1 and
                      all(d["time_s"]==t/1000 and d["camera"]==name and
                          p.THRESHOLD<=d["confidence"]<=1. for d in det),"detector mismatch")
                rows.extend(det)
            pose = (*a["pose"],0.)
            fix = tracker.update(rows,lambda s:pose if s==t/1000 else None,done/1000)
            if paired:
                fixes[t] = None if fix is None else vars(fix)
                check(a["rear"]==bool(a["rear_rows"]) and a["views"]==["front","rear"],"rear evidence")
        if done+7<=stop:
            ev = sides.pop(t)
            check(a["side_ready"]==done+7 and ev["done_ns"]==when(done+7)
                  and ev["sensor_ns"]==when(t) and ev["paired"]==paired
                  and a["event"]=={k:ev[k] for k in ("proposal","edge","lk")},"side timing or contents")
            hit = ev["proposal"]
            x = None if hit is None else (hit["box"][0]+hit["box"][2])*.5
            check(trend.step(t,x)==ev["edge"], "changed motion estimate")
        else:
            check("event" not in a and "side_ready" not in a,"late result escaped")
    check(not sides,"unmatched edge event")
    return fixes


def detour(row,sample,truth):
    ex,cmd = row["policy_execution"],sample["cmd"]
    if (not ex or (row["policy_use"] or {}).get("fix") or ex["execute"]["active_skill"]!=8
            or cmd["action"] in ("stop","hold_goal")):
        return None
    route = p.guard.route
    car,kin = route.inputs(ex,0)
    if kin[0]<0:
        return None
    turn = route.locked_route(ex,0,car,kin,request=[cmd["vx_m_s"],cmd["vy_m_s"]])
    if not (turn and turn["local_detour"] and turn["request_matches_local"]):
        return None
    ref = route.locked_route(ex,0,car,kin,ref_xy=truth)
    return dict(age_ms=round(kin[4]*1000), historical=not ref["reference"]["would_detour"],
                admitted=sample["motion"]["applied"]==cmd)


def measure(z, *, pixels=True):
    key = z["key"]
    seed,dx,arm,watch,grip = key
    mode = z["mode"]
    trace = z["trace"]
    phase,delay = lab.CLOCKS[z["clock"]]
    check(trace["sent_frames"]==0 and trace["source"]=="synthetic" and trace["shadow_only"]
          and z["surveyed"]==(mode in gate.WIRE) and watch=="watch","unauthorized output")
    rows = trace["rows"]
    end = z["end_ms"]
    check(0<end<=END and end%10==0 and len(rows)==len(z["samples"])+1 and
          len(z["samples"])==min(end//150+1,lab.TICKS) and rows[-1]["tick_ns"]==when(end)
          and rows[-1]["reason"]=="end","wrong duration")
    packets = {v["ms"]:v for v in z["packets"]}
    world = p.Fixture(seed,dx,arm)
    pairs = []
    car = p.Vehicle(rows,pairs,watch,grip)
    car.brake = gate.Decision(mode,packets,surveyed=z["surveyed"])
    consumed,inputs,interventions = [],[],{}
    late,missed = 0,0
    with lab.wire(mode if z["surveyed"] else "stock",delay):
        for i,s in enumerate(z["samples"]):
            t = i*150
            row = rows[i]
            obs = row["observation"]
            check(row["tick_ns"]==row["done_ns"]==when(t),"wrong policy slot")
            a = gate.packet_at(packets,obs,t)
            expected = (i-1-int(phase+85>150))*150+phase
            if expected<0:
                check(a is None,"read pending pair")
                missed += int(i>0)
            else:
                check(a and a["ms"]==expected and obs["begin_ns"]==when(expected+10)
                      and len(a["pieces"])==obs["pieces"],"incorrect frame consumed")
                inputs.append((t,a,obs))
                late += int(a["side_ready"]>t) if "side_ready" in a else 1
            if i:
                pairs.append(dict(state=None,detections=([dict(camera="rear")] if a and a["rear"] else [])))
            fix = (row["policy_use"] or {}).get("fix")
            if fix:
                check(a and fix==dict(exposure_ns=when(expected),ready_ns=when(expected+85),
                                      delivered_ns=when(t)), "wrong fix timestamp")
                consumed.append(t)
            actual,_ = car.advance(s["cmd"],i)
            check(lab.fingerprint(actual)==lab.fingerprint(s["motion"]),"wire, decision or motion mismatch")
            g = actual["guard"]
            check(g["used_side"]==bool(a and expected+92<=t and t-expected<=150),"future side result")
            if g["action"]!="native":
                interventions[str(t)] = g["action"]
    for j in range(10,end+1,10):
        check(not world.boundary(car.history[j//5],j/1000),"undetected cutoff")
    if end<END:
        check(world.boundary(car.history[end//5+2],(end+10)/1000)==z["reason"],"wrong boundary")
    else:
        check(z["reason"]=="horizon","unexplained end")
    fixes = audit_frames(z,world,car,pixels)
    for t,a,obs in inputs:
        check(lab.fingerprint(fixes[a["ms"]])==lab.fingerprint(obs["fix"]),"paired fix changed")
    # Everything below is evaluation-only.
    xy = np.asarray(car.history[:end//5+1])
    history = {}
    if arm!="absent":
        other = np.array([p.c.path(arm,dx,j/200) for j in range(len(xy))])
        rel = other-xy
        def first(r):
            return next((i*5 for i,(a,b) in enumerate(zip(rel,rel[1:]),1)
                         if p.guard.geo.crosses(a,b,r)),None)
        danger,contact = first(328.),first(294.)
        margin = round(float(np.abs(rel).max(axis=1).min())-328,3)
        for i,s in enumerate(z["samples"]):
            item = detour(rows[i],s,other[i*30].tolist())
            if item:
                history[str(i*150)] = item
    else:
        danger=contact=margin=None
    room = [int(t) for t,v in interventions.items() if v=="room"]
    reversal = None
    if room:
        t = room[0]
        raw = np.array([v for s in z["samples"] for v in s["motion"]["sampled_body"]],np.int32)
        effective = lab.edge_flip.cleared(raw) if mode=="mcu" else raw
        def below(v,threshold,step):
            a = np.flatnonzero(v[t//step:end//step]<threshold)
            return int(a[0])*step if len(a) else None
        first_neg = below(effective[:,0],0,10)
        crossed = below(np.diff(xy[:,0]),-.025,5)
        zeros = None if first_neg is None else int(np.count_nonzero(effective[t//10:(t+first_neg)//10,0]==0))
        reversal = dict(request=t, sampled_negative=first_neg, zero_samples=zeros,
                        reverse_ms=None if crossed is None else crossed+5)
    clear = end==END and danger is None and contact is None
    return dict(clear=clear,end_ms=end,reason=z["reason"],guard_ms=danger,margin=margin,
                contact=contact is not None or z["reason"]=="contact",fixes=consumed,
                history=history,actions=interventions,room=room,reversal=reversal,
                progress=round(300-math.dist(xy[-1],[750.,1000.]),3) if end==END else None,
                final_xy=xy[-1].round(4).tolist(),side_late=late,no_pair=missed)
