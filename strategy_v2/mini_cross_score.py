"""Independently recount offline visibility and paired outcomes after crossing."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

from strategy_v2 import mini_cross as c, mini_corridor as geo
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare


def protocol(root):
    meta=c.read(root/"finished.json")
    if (dict(meta,files={})!=c.read(root/"protocol.json")
        or meta["reference"]!=c.digest(c.REFERENCE/"protocol.json")
        or meta["arms"]!=list(c.ARMS) or meta["verified"]!=120 or meta["seeds"]!=c.SEEDS
        or set(meta["files"])!={f"{d}_{s}{suffix}.csv" for d,s,_ in c.batches() for suffix in ("","_events")}
        or meta["schedule"]!={str(b):c.g.stamp(c.schedule(group)) for _,b,group in c.batches()}):
        raise ValueError("unexpected crossing protocol")
    return meta


def classify(row,game):
    raw={k:float(row[k]) for k in (*c.FIELDS,*c.TRUTH)}
    if not all(map(math.isfinite,raw.values())):
        raise ValueError("nonfinite event")
    def xy(x,y):
        return raw[x],raw[y]
    t=int(row["tick"])
    age=int(raw["age_plus_one"])-1
    visible=raw["visible"]
    a=t-age
    if (age<0 or t*30>=game["steps"] or age+1!=raw["age_plus_one"] or a<game["first_fix"]
        or (a>0 and a*30//40==(a-1)*30//40) or visible not in (0.,1.)
        or not 0<=raw["kin_age"]<1.5 or not 0<raw["tau"]<=.280001):
        raise ValueError("bad age or frame")
    if (visible==1.)!=(age==0 or (age==1 and t*30//40==(t-1)*30//40)):
        raise ValueError("visibility contradicts last confirmation")
    if (raw["kin_age"]==0.)!=bool(visible):
        raise ValueError("unexpected filter clock")
    phase="fresh" if age==0 else "held" if visible else "missing"
    me=xy("mx","my")
    anchor=xy("ax","ay")
    direct=xy("dx","dy")
    tau=raw["tau"]
    bits=geo.decisions(me,anchor,xy("vx","vy"),direct,tau,.15*age)
    if raw["bits"]!=sum(int(bits[k])<<i for i,k in enumerate(c.ARMS[3:])):
        raise ValueError(f"CPU and GPU disagree at {t}")
    if not geo.static(me,xy("fx","fy"),direct,tau):
        raise ValueError("stock trace missed obstacle")
    own=xy("x","y")
    op=xy("op_x","op_y")
    last=xy("op_anchor_x","op_anchor_y")
    if age==0 and op!=last:
        raise ValueError("current confirmation with different truth")
    def future(k):
        p=xy(f"op_{k*150}_x",f"op_{k*150}_y")
        if (t+k)*30>=game["steps"]:
            if p!=(-1.,-1.):
                raise ValueError("post-goal future")
            return None
        if min(p)<0.:
            raise ValueError("missing endpoint")
        return p
    now=geo.static(own,op,direct,tau)
    previously=geo.static(own,last,direct,tau)
    later=[geo.audit_segment(own,op,future(1),future(2),direct,tau,pad) for pad in (328.,294.)]
    if later[1] and not later[0]:
        raise ValueError("inconsistent swept envelopes")
    return dict(t=t,age=age,phase=phase,clear_now=not now,vacated=previously and not now,
                clear=later[0] is False,contact=later[1] is True,unknown=later[0] is None,
                underaged=raw["kin_age"]+.01<.15*age,choices=dict(late=t>8 and not visible,**bits))


def validate(game,events):
    check_fix_times(game)
    stock=game["lag"]
    ticks=[e["t"] for e in events]
    if (len(ticks)!=stock["events"] or ticks!=sorted(set(ticks))
        or stock["trigger"]!=(ticks[0] if ticks else -1)
        or events and (events[0]["phase"]=="missing")!=bool(stock["visible_trigger"]==0)):
        raise ValueError("invalid event timeline")
    for k,z in game.items():
        check_counters(z)
        n=(z["steps"]+29)//30
        if (z["dr"]!=stock["dr"] or z["first_fix"]!=stock["first_fix"]
            or not 0<=z["actions"]<=z["events"]<=n or not 0<=z["held"]<=n
            or not -1<=z["wire"]<n or not -1<=z["changed"]<n
            or (z["actions"]==0)!=(z["changed"]==-1)
            or (z["events"]==0)!=(z["trigger"]==-1)):
            raise ValueError("unpaired trial")
        if k!="clock":
            if any(z[f]!=stock[f] for f in ("trigger","skill_trigger","visible_trigger")):
                raise ValueError("first avoidance changed")
            first=next((e["t"] for e in events if e["choices"].get(k,False)),-1)
            if z["changed"]!=first or (z["wire"]>=0 and (first<0 or z["wire"]<first)):
                raise ValueError("changed before intervention or missed first event")
        elif z["actions"] or (z["wire"]>=0 and not z["held"]):
            raise ValueError("unexpected filter effect")
        if z["wire"]<0 and any(z[f]!=stock[f] for f in
                ("steps","winner","seconds","alerts","press_peak","touch_ticks","risk_ticks")):
            raise ValueError("same commands gave different outcomes")


def tally(events):
    return dict(events=len(events),**{s:sum(e[s] for e in events) for s in
            ("underaged","clear_now","vacated","clear","contact","unknown")},
            vacated_clear=sum(e["vacated"] and e["clear"] for e in events),
            clear_both=sum(e["clear_now"] and e["clear"] for e in events),
            return_risk=sum(e["clear_now"] and e["contact"] for e in events))


def totals(rows):
    data=summary(rows,c.ARMS)
    for k in c.ARMS:
        z=[r[k] for r in rows]
        data[k].update(wire=sum(v["wire"]>=0 for v in z),actions=sum(v["actions"] for v in z),
            held=sum(v["held"] for v in z),triggered=sum(v["events"]>0 for v in z),
            risk=sum(v["risk_ticks"]>0 for v in z),press600=sum(v["press_peak"]>=120 for v in z),
            clean=sum(v["won"] and not v["alerts"] for v in z))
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
        for key,game in zip(layout,games,strict=True):
            if not all(z["valid"] for z in game.values()):
                continue
            if domain=="fixed" and game["lag"]["dr"]:
                raise ValueError("unexpected delay")
            events=[classify(r,game["lag"]) for r in stream[key]]
            validate(game,events)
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
    flat=[x for group in groups for x in group]
    entry=[g[0] for g in groups if g]
    def phase(events):
        return {p:tally([x for x in events if x["phase"]==p]) for p in ("fresh","held","missing")}
    # Evaluate each intervention on the identical baseline path and again on
    # its first opportunity per game, avoiding overweighting long stand-offs.
    first={}
    masked={}
    for arm in ("late",*c.ARMS[3:]):
        eligible=[[e for e in g if e["choices"][arm]] for g in groups]
        first[arm]=tally([e[0] for e in eligible if e])
        masked[arm]=tally([e for g in eligible for e in g])
    return dict(starts=960,invalid=960-len(rows),boards=len({k[1] for k in keys}),
        totals=totals(rows),domain=split(0),role=split(2),paired=by_metric(lambda z:z["won"]),
        clean=by_metric(lambda z:z["won"] and not z["alerts"]),risk=by_metric(lambda z:z["risk_ticks"]>0),
        press600=by_metric(lambda z:z["press_peak"]>=120),
        geometry=dict(all=tally(flat),phase=phase(flat),initial=phase(entry),
            ages=dict(sorted(Counter(str(e["age"]) for e in flat).items())),
            eligible=masked,first=first,vacated_games=sum(any(e["vacated"] for e in g) for g in groups),
            vacated_clear_games=sum(any(e["vacated"] and e["clear"] for e in g) for g in groups)))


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
    print(result["geometry"]["phase"])
    for k in c.ARMS:
        v=result["totals"][k]
        print(k,*[v[f] for f in ("wins","clean","wire","alerts","risk","press600")],result["paired"].get(k))
