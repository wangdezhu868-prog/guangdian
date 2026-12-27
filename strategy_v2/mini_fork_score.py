"""CPU recount and pre-action checks of the two executor branches."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

from strategy_v2 import mini_fork as c, mini_commit_score as audit
import numpy as np
from strategy_v2.mini_gmr_score import verify_file,load_batch,summary,compare


def protocol(root):
    meta=c.read(root/"finished.json")
    if (dict(meta,files={})!=c.read(root/"protocol.json")
        or meta["reference"]!=c.digest(c.REFERENCE/"protocol.json")
        or meta["arms"]!=list(c.ARMS) or meta["verified"]!=240 or meta["primary"]!=["empty","lag"] or meta["seeds"]!=c.SEEDS
        or set(meta["files"])!={f"{d}_{s}{suffix}.csv" for d,s,_ in c.batches() for suffix in ("","_events")}
        or meta["schedule"]!={str(b):c.g.stamp(c.schedule(group)) for _,b,group in c.batches()}):
        raise ValueError("unexpected interruption protocol")
    for key in ("mini_fork.py","mini_fork_kernel.py"):
        expected=meta["sha256"]["strategy_v2/"+key]
        if c.digest(c.ROOT/key)==expected:
            continue
        # In 739bd64 CUDA accepted a parameter named 'new'. The CPU Warp
        # backend emits a C++ member, so verify the exact historical spelling.
        from hashlib import sha256
        original=(c.ROOT/key).read_bytes().replace(b"proposal_path",b"new")
        if (key!="mini_fork_kernel.py" or
            expected!="117566241664c3ab3eebf8e1d38af21745a2ab5261500b3323d94fbf77dc21f1" or
            sha256(original).hexdigest()!=expected):
            raise ValueError("runner changed")
    return meta


def allowed(e):
    if "now" not in e["allowed"]:
        return set()
    names={"now"}
    if e["pp"]!=3 or e["old_k"]>=3 or e["new_age"]>=100:
        return names
    if e["new_age"]<=float(np.float32(.3))<e["old_age"]:
        names.add("recent")
    if not e["new_turn"]:
        names.add("glide")
    if e["old_age"]==100:
        names.add("empty")
        if e["tick"]>8:
            names.add("late")
        if not e["new_turn"]:
            names.add("rescue")
    else:
        names.add("occupied")
    return names


def decode(stream,game):
    events=audit.decode(stream,game)
    for e,r in zip(events,stream,strict=True):
        data={k:float(r[k]) for k in c.FIELDS[18:]}
        if "now" not in e["allowed"] and any(data.values()):
            raise ValueError("shadow outside decision")
        if any(not math.isfinite(v) or not k.endswith("age") and not v.is_integer()
               for k,v in data.items()):
            raise ValueError("bad shadow value")
        e.update(data)
        if not (0<=e["old_age"]<=100 and 0<=e["new_age"]<=100
                and 0<=e["old_k"]<=6 and 0<=e["new_k"]<=6):
            raise ValueError("bad shadow state")
        if "now" in e["allowed"] and (e["old_k"]<e["phase"] or e["new_age"]==100):
            raise ValueError("lost selected gold strip or regressed phase")
        for k in ("prev","old","new"):
            cmd=tuple(int(e[k+"_"+j]) for j in "xy")
            if sum(map(abs,cmd))>649:
                raise ValueError("bad wheel budget")
            e[k]=cmd
            e[k+"_turn"]=any(p*q<0 for p,q in zip(e["prev"],cmd))
        e["allowed"]=allowed(e)
        if sum(1<<c.ARMS.index(k) for k in e["allowed"])!=e["fork"]:
            raise ValueError("fork mismatch")
    return events


def validate(game,events,profile):
    audit.validate(game,events,profile)
    for name,z in game.items():
        event=next((e for e in events if name in e["allowed"]),None)
        if event and (event["old"]!=event["new"])!=(z["wire"]==z["first"]):
            raise ValueError("predicted UART divergence disagrees with paired execution")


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
    eligible=[e for e in raw if "now" in e["allowed"]]
    counts=Counter()
    for e in eligible:
        counts["changed"]+=e["new"]!=e["old"]
        counts["old_turn"]+=e["old_turn"]
        counts["new_turn"]+=e["new_turn"]
        counts["added_turn"]+=e["new_turn"] and not e["old_turn"]
        counts["avoided_turn"]+=e["old_turn"] and not e["new_turn"]
        counts["post_push"]+=e["pp"]==3 and e["old_k"]>=3
        counts["non_strip"]+=e["pp"]!=3
        counts.update(e["allowed"])
    # Partition NOW by pre-treatment features. Each first decision contributes
    # to exactly one bucket. Outcomes are from actual matches, never rollouts.
    def slice_by(fn):
        v={}
        for game,stream in zip(rows,groups,strict=True):
            e=next((e for e in stream if "now" in e["allowed"]),None)
            if not e:
                continue
            key=fn(e)
            b=v.setdefault(key,dict(n=0,added=0,lost=0,changed=0))
            b["n"]+=1
            z=game["now"]["won"]-game["lag"]["won"]
            b["added"]+=int(z>0)
            b["lost"]+=int(z<0)
            b["changed"]+=int(e["new"]!=e["old"])
        return dict(sorted(v.items()))
    diagnostics=dict(calls=len(raw),eligible=len(eligible),counts=dict(counts),
        first=slice_by(lambda e:next((k for k in ("empty","occupied") if k in e["allowed"]),
                                     "post_push" if e["pp"]==3 else "non_strip")),
        turns=slice_by(lambda e:f"old{int(e['old_turn'])}_new{int(e['new_turn'])}"))
    return dict(starts=960,invalid=960-len(rows),boards=len({k[1] for k in keys}),
        totals=totals(rows),domain=split(0),role=split(2),paired=by_metric(lambda z:z["won"]),
        clean=by_metric(lambda z:z["won"] and not z["alerts"]),risk=by_metric(lambda z:z["risk_ticks"]>0),
        press600=by_metric(lambda z:z["press_peak"]>=120),proposals=diagnostics,
        contrasts={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in
                   (("empty","occupied"),("empty","now"),("rescue","empty"),("late","empty"))})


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
    print(result["proposals"])
    for k in c.ARMS:
        v=result["totals"][k]
        print(k,*[v[f] for f in ("wins","clean","interrupted","wire","turns","alerts","risk","press600")],result["paired"].get(k))
