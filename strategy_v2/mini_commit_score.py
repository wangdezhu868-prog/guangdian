"""Recount plan interruptions and terminal deliveries on paired trajectories."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

from strategy_v2 import mini_commit as c
import numpy as np
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare


def protocol(root):
    meta=c.read(root/"finished.json")
    if (dict(meta,files={})!=c.read(root/"protocol.json")
        or meta["reference"]!=c.digest(c.REFERENCE/"protocol.json")
        or meta["arms"]!=list(c.ARMS) or meta["verified"]!=120 or meta["seeds"]!=c.SEEDS
        or set(meta["files"])!={f"{d}_{s}{suffix}.csv" for d,s,_ in c.batches() for suffix in ("","_events")}
        or meta["schedule"]!={str(b):c.g.stamp(c.schedule(group)) for _,b,group in c.batches()}):
        raise ValueError("unexpected interruption protocol")
    return meta


def eligibility(t,count,can_push,viable,old,new):
    if not count:
        return set()
    names={"any"} if count>=2 else set()
    if not can_push:
        names.add("now")
        if count>=2:
            names.add("twice")
            if t>8:
                names.add("late")
            if count>=3:
                names.add("third")
            if not viable:
                names.add("lost")
            if np.float32(old)-np.float32(new)>np.float32(194.4):
                names.add("save")
    return names


def decode(stream,game):
    out=[]
    prev=None
    for row in stream:
        v={k:float(row[k]) for k in c.FIELDS}
        t=int(row["tick"])
        if t%2 or not 0<=t*30<game["steps"] or prev and t<=prev["tick"]:
            raise ValueError("network clock")
        if (not all(map(math.isfinite,v.values())) or v["call"]!=1 or abs(v["now"]-.15*t)>.0001
            or any(v[k] not in (0,1) for k in ("native","stall","feasible","incumbent","seen"))
            or any(not v[k].is_integer() for k in ("current","phase","pp","count","after","bits"))
            or not -1<=v["current"]<12 or not 0<=v["phase"]<=6 or not 0<=v["pp"]<=6):
            raise ValueError("invalid proposal state")
        same=prev and prev["tick"]+2==t and all(v[k]==prev[k] for k in ("current","birth"))
        live=v["current"]>=0 and v["phase"]<6 and v["now"]<v["expiry"] and not v["stall"]
        continuing=live and not v["native"]
        denied=continuing and v["feasible"] and v["current"]!=10
        pushing=v["phase"]>=v["pp"] and v["pp"]<5
        streak=(1+int(prev["count"]) if same else 1) if denied else 0
        if (streak!=v["count"] or min(v["remaining"],v["replacement"])<0
                or not denied and any(v[k] for k in ("remaining","replacement","incumbent"))):
            raise ValueError("consecutive proposals")
        allowed=eligibility(t,streak,pushing,v["incumbent"],v["remaining"],v["replacement"])
        if sum(1<<c.ARMS.index(k) for k in allowed)!=v["bits"]:
            raise ValueError("GPU and CPU gates disagree")
        if continuing and (v["after"]!=v["current"] or v["birth"]!=v["committed"]):
            raise ValueError("unexpected route replacement")
        if not continuing and v["feasible"] and (v["after"]!=10 or abs(v["committed"]-v["now"])>.0001):
            raise ValueError("missed natural commit")
        prev=dict(v,tick=t,allowed=allowed,pushing=pushing,denied=bool(denied),
                  installed=bool(not continuing and v["feasible"]))
        out.append(prev)
    return out


def validate(game,events,profile):
    check_fix_times(game)
    stock=game["lag"]
    if (stock["wire"]!=-1 or stock["calls"]!=len(events)
            or stock["native"]!=sum(e["native"] for e in events)
            or stock["denied"]!=sum(e["denied"] for e in events)):
        raise ValueError("proposal counts")
    for name,z in game.items():
        check_counters(z)
        n=(z["steps"]+29)//30
        arrival,on_time=c.final_delivery(z["steps"],z["dr"],profile)
        if (z["dr"]!=stock["dr"] or z["arrival"]!=arrival or z["changes"]!=n-z["dr"]
            or z["delivered"]!=max(0,n-1-z["dr"])+int(on_time)
            or z["turns"]!=(z["reversals"] if on_time else z["prior_turns"])
            or not 0<=z["turns"]<=max(z["delivered"]-1,0)
            or z["reversals"]-z["prior_turns"] not in (0,1)):
            raise ValueError("last sample")
        expected=next((e["tick"] for e in events if name in e["allowed"]),-1)
        if (expected!=z["first"] or (z["forced"]>0)!=(expected>=0)
            or not 0<=z["forced"]<=z["denied"]<=z["calls"]<=(n+1)//2
            or not 0<=z["held"]<=n//2 or not 0<=z["native"]<=z["calls"] or not 0<=z["better"]<=n
            or not -1<=z["wire"]<n or (z["wire"]>=0 and not 0<=expected<=z["wire"])):
            raise ValueError("unmatched interruption")
        if z["wire"]<0 and any(z[k]!=stock[k] for k in
                ("winner","steps","seconds","alerts","risk_ticks","touch_ticks","press_peak",
                 "delivered","turns","first_fix")):
            raise ValueError("unmatched physical outcome")


def totals(rows):
    data=summary(rows,c.ARMS)
    for name in c.ARMS:
        zz=[g[name] for g in rows]
        data[name].update({q:sum(v[q] for v in zz) for q in ("calls","held","native","denied","forced",
                         "changes","delivered","turns","reversals","touch_ticks","risk_ticks","steps")})
        data[name].update(wire=sum(v["wire"]>=0 for v in zz),interrupted=sum(v["first"]>=0 for v in zz),
            immediate=sum(v["wire"]==v["first"]>=0 for v in zz),
            risk=sum(v["risk_ticks"]>0 for v in zz),press600=sum(v["press_peak"]>=120 for v in zz),
            clean=sum(v["won"] and not v["alerts"] for v in zz))
    return data


def scores(root):
    meta=protocol(root)
    rows,keys,groups=[],[],[]
    for domain,b,layout in c.batches():
        file=verify_file(root,meta,f"{domain}_{b}.csv")
        events=verify_file(root,meta,f"{domain}_{b}_events.csv")
        games=load_batch(file,domain,layout,c.ARMS)
        stream={key:[] for key in layout}
        with events.open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                stream[int(r["seed"]),r["role"],int(r["side"])].append(r)
        for key,game,profile in zip(layout,games,c.schedule(layout)[:len(layout)],strict=True):
            if not all(z["valid"] for z in game.values()):
                continue
            if domain=="fixed" and game["lag"]["dr"]:
                raise ValueError("unexpected delay")
            events=decode(stream[key],game["lag"])
            validate(game,events,profile)
            keys.append((domain,*key))
            rows.append(game)
            groups.append(events)
    if not rows or len(set(keys))!=len(rows):
        raise ValueError("invalid sample")
    def by_metric(fn):
        converted=[{k:{"won":int(fn(z))} for k,z in r.items()} for r in rows]
        return {k:compare(keys,converted,k,"lag") for k in c.ARMS[1:]}
    def split(idx):
        return {u:totals([r for key,r in zip(keys,rows,strict=True) if key[idx]==u])
                for u in sorted({key[idx] for key in keys})}
    raw=[e for g in groups for e in g]
    def causes(name):
        first=[next((e for e in g if name in e["allowed"]),None) for g in groups]
        by_state={}
        for label,test in (("return",lambda e:e["current"]==0),("other",lambda e:e["current"]!=0),
                          ("pushing",lambda e:e["pushing"]),("no_route",lambda e:not e["incumbent"]),
                          ("unseen",lambda e:not e["seen"])):
            subset=[r for r,e in zip(rows,first) if e and test(e)]
            wins=[r[name]["won"]-r["lag"]["won"] for r in subset]
            by_state[label]=[len(subset),wins.count(1),wins.count(-1)]
        return by_state
    denied=[e for e in raw if e["denied"]]
    diagnostics=dict(calls=len(raw),commits=sum(e["installed"] for e in raw),denied=len(denied),
        native=sum(int(e["native"]) for e in raw),pushing=sum(e["pushing"] for e in denied),
        current=dict(sorted(Counter(str(int(e["current"])) for e in denied).items())),
        games=sum(any(e["denied"] for e in g) for g in groups),
        first={name:causes(name) for name in c.ARMS[1:]})
    return dict(starts=960,invalid=960-len(rows),boards=len({k[1] for k in keys}),
        totals=totals(rows),domain=split(0),role=split(2),paired=by_metric(lambda z:z["won"]),
        clean=by_metric(lambda z:z["won"] and not z["alerts"]),risk=by_metric(lambda z:z["risk_ticks"]>0),
        press600=by_metric(lambda z:z["press_peak"]>=120),proposals=diagnostics,
        contrasts={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in
                   (("now","twice"),("third","twice"),("any","twice"),("late","twice"),
                    ("lost","twice"),("save","twice"))})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=scores(args.root)
    out=args.root/"score.json"
    if args.save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    elif out.exists() and result!=c.read(out):
        raise ValueError("score archive mismatch")
    print(result["boards"],result["starts"],result["invalid"])
    print({k:v for k,v in result["proposals"].items() if k!="first"})
    for k in c.ARMS:
        v=result["totals"][k]
        print(k,*[v[f] for f in ("wins","clean","interrupted","wire","turns","alerts","risk","press600")],result["paired"].get(k))
