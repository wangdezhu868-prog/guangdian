"""Paired influence of a board, side and opponent on the two frozen fork studies."""
from argparse import ArgumentParser
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import mini_fork as f,mini_fork_score as score,mini_fork_verify as verify
from .mini_race_gpu import ROLES

SECOND=f.ROOT/"results/mini_witness/matches"
ARMS=("empty","now","occupied","glide")
DOMAINS=("fixed","noise")
BOOT=16384


def require(condition,why):
    if not condition:
        raise ValueError(why)


def load(root):
    meta=score.protocol(root)
    saved=f.read(root/"score.json")
    boards=[]
    for domain,batch,layout in f.batches():
        def verified(suffix):
            return score.verify_file(root,meta,f"{domain}_{batch}{suffix}.csv")
        games=score.load_batch(verified(""),domain,layout,f.ARMS)
        events={k:[] for k in layout}
        with verified("_events").open(encoding="utf8",newline="") as stream:
            for r in csv.DictReader(stream):
                events[int(r["seed"]),r["role"],int(r["side"])].append(r)
        table=f.schedule(layout).reshape(len(f.ARMS),len(layout),402)
        require((table==table[:1]).all(),"unpaired arm schedule")
        for i in range(0,len(layout),8):
            seed=layout[i][0]
            n=seed-f.SEEDS[domain]
            beat,mcu=f.g.phase(f.g.SEEDS[domain]+n)
            offsets=table[0,i,2:]
            cost=f.g.costs(seed)
            sample=f.g.timeline(cost,beat,mcu,True)
            require(layout[i:i+8]==[(seed,r,s) for r in ROLES for s in (0,1)],"incomplete board")
            require((table[:,i:i+8]==table[0,i]).all() and table[0,i,0]==1
                    and np.array_equal(offsets,(sample+4999)//5000)
                    and (offsets%2==table[0,i,1]).all(),"schedule mismatch")
            group=games[i:i+8]
            dr=group[0]["lag"]["dr"]
            for key,game in zip(layout[i:i+8],group,strict=True):
                require(all(z["valid"] and z["dr"]==dr for z in game.values())
                        and (domain!="fixed" or dr==0),"invalid game or unmatched delay")
                score.validate(game,score.decode(events[key],game["lag"]),table[0,i])
                for z in game.values():
                    w=z["wire"]
                    seen=0<=w<z["delivered"]
                    # Incoming source w is applied at substep k of control w+dr.
                    require(seen==(w>=0 and (w+dr)*30+int(offsets[w])<z["steps"]),
                            "wrong terminal delivery")
                    require(seen or (z["winner"],z["steps"])==
                            (game["lag"]["winner"],game["lag"]["steps"]),"effect before delivery")
                    z["sampled"]=seen
            boards.append(dict(seed=seed,domain=domain,index=n,dr=dr,beat=beat,mcu=mcu,
                               cost=cost,offsets=offsets,games=group))
    require([(v["domain"],v["index"]) for v in boards]==[(d,i) for d in DOMAINS for i in range(60)],
            "missing boards")
    keys=[(b["domain"],b["seed"],r,s) for b in boards for r in ROLES for s in (0,1)]
    rows=[game for b in boards for game in b["games"]]
    require(saved["starts"]==960 and saved["boards"]==120 and not saved["invalid"]
            and score.totals(rows)==saved["totals"],"changed outcomes")
    for arm in ARMS:
        require(score.compare(keys,rows,arm,"lag")==saved["paired"][arm],"changed paired estimates")
    return boards,meta


def outcome(x):
    return dict(added=int((x>0).sum()),lost=int((x<0).sum()),net=int(x.sum()))


def concordance(x,y):
    """Only count direction agreement where both matched contrasts are nonzero."""
    xy=x*y
    return dict(same=int((xy>0).sum()),opposite=int((xy<0).sum()),
                either=int(((x!=0)|(y!=0)).sum()),pairs=int(xy.size))


def influence(x,seeds):
    require(x.shape==(len(seeds),4,2) and np.isin(x,(-1,0,1)).all(),"board contrasts")
    net=x.sum((1,2))
    total=int(net.sum())
    order=np.argsort(-np.sign(total)*net,kind="stable")
    required=0
    if total:
        required=int(np.flatnonzero(np.sign(total)*net[order].cumsum()>=abs(total))[0])+1
    pairs=list(combinations(range(4),2))
    left,right=zip(*pairs)
    return dict(**outcome(x),per_board={str(v):int((net==v).sum()) for v in sorted(set(net))},
                positive=int((net>0).sum()),negative=int((net<0).sum()),
                cancelling=int(((net==0)&(x!=0).any((1,2))).sum()),
                leave_one_out_net=[int(total-net.max()),int(total-net.min())],
                min_removals_to_erase_sign=required,
                example_removals=[seeds[j] for j in order[:required]],
                role={r:outcome(x[:,j,:]) for j,r in enumerate(ROLES)},
                side={s:outcome(x[:,:,j]) for j,s in enumerate(("red","white"))},
                different_opponents_same_side=concordance(x[:,left,:],x[:,right,:]),
                opposite_sides_same_opponent=concordance(x[:,:,0],x[:,:,1]))


def matrix(boards,arm):
    def field(fn):
        return np.array([[fn(g[arm],g["lag"]) for g in b["games"]] for b in boards]).reshape(-1,4,2)
    x=field(lambda z,r:z["won"]-r["won"])
    first=field(lambda z,r:z["first"])
    early=field(lambda z,r:z["wire"]>=0 and not z["sampled"])
    return x,first,early


def study(boards):
    data={}
    for arm in ARMS:
        x,first,early=matrix(boards,arm)
        n=first>=0
        by_domain={}
        for d in DOMAINS:
            for dr in ((0,) if d=="fixed" else (0,1)):
                mask=np.array([b["domain"]==d and b["dr"]==dr for b in boards])
                by_domain[f"{d}_{dr}"]=dict(boards=int(mask.sum()),interventions=int(n[mask].sum()),
                                              **outcome(x[mask]))
        data[arm]=dict(**influence(x,[b["seed"] for b in boards]),strata=by_domain,
                       interventions=int(n.sum()),different_request_after_end=int(early.sum()))
    # These switches are often the same decision, not independent confirmations.
    x,a,_=matrix(boards,"occupied")
    y,b,_=matrix(boards,"glide")
    cells={}
    for name,mask in (("same_first",(a>=0)&(a==b)),("different_first",(a>=0)&(b>=0)&(a!=b)),
                      ("occupied_only",(a>=0)&(b<0)),("glide_only",(b>=0)&(a<0))):
        cells[name]=dict(n=int(mask.sum()),occupied=outcome(x[mask]),glide=outcome(y[mask]),
                         **concordance(x[mask],y[mask]))
    return dict(arms=data,overlap=cells)


def match_clocks(a,b):
    require(len(a)==len(b)==120 and len({v["seed"] for v in a+b})==240,"shared or missing board")
    for u,v in zip(a,b,strict=True):
        require(all(u[k]==v[k] for k in ("domain","index","beat","mcu")),"unmatched nominal phase")
        require(all((w["seed"]%2)==((w["beat"]//5000)%2) for w in (u,v)),"parity changed")
    return dict(pairs=len(a),same_cost_vectors=sum(np.array_equal(u["cost"],v["cost"]) for u,v in zip(a,b)),
                same_offset_vectors=sum(np.array_equal(u["offsets"],v["offsets"]) for u,v in zip(a,b)),
                same_delay=sum(u["dr"]==v["dr"] for u,v in zip(a,b)),
                distinct_domain_phases=len({(u["domain"],u["beat"],u["mcu"]) for u in a}))


def shifts(a,b):
    # Independent boards in each domain and study. Do not pair new boards by ordinal.
    rng=np.random.default_rng(844031)
    samples=np.zeros((BOOT,len(ARMS)),np.int32)
    for sign,boards in ((-1,a),(1,b)):
        for d in DOMAINS:
            group=[q for q in boards if q["domain"]==d]
            y=np.stack([matrix(group,arm)[0].sum((1,2)) for arm in ARMS],axis=1).astype(np.int32)
            selected=rng.integers(0,len(y),(BOOT,len(y)))
            samples+=sign*y[selected].sum(1,dtype=np.int32)
    report={}
    for j,arm in enumerate(ARMS):
        x,y=[matrix(boards,arm)[0].sum((1,2)) for boards in (a,b)]
        labels=[f'{u["domain"]}_{u["dr"]}_{v["dr"]}' for u,v in zip(a,b,strict=True)]
        parts={}
        for label in sorted(set(labels)):
            use=np.asarray(labels)==label
            parts[label]=dict(pairs=int(use.sum()),old=int(x[use].sum()),new=int(y[use].sum()))
        bounds=np.quantile(samples[:,j]*100./960,[.025,.975])
        report[arm]=dict(shift_pp=round(float((y-x).sum())*100/960,3),
                         independent_board_interval95_pp=bounds.round(3).tolist(),
                         phase_comparisons=parts,phase_signs=concordance(x,y))
    return report


def board_rows(studies):
    for name,boards in studies.items():
        values={arm:matrix(boards,arm)[0] for arm in ARMS}
        for i,b in enumerate(boards):
            row=dict(study=name,seed=b["seed"],domain=b["domain"],index=b["index"],
                     heartbeat_us=b["beat"],mcu_us=b["mcu"],dr=b["dr"])
            for arm,x in values.items():
                row[arm]=int(x[i].sum())
                for j,role in enumerate(ROLES):
                    for s,color in enumerate(("red","white")):
                        row[f"{arm}_{role}_{color}"]=int(x[i,j,s])
            yield row


def audit():
    require(f.read(SECOND.parent/"design.json")==verify.design() and
            f.read(SECOND.parent/"replay.json")==dict(games=960,events=827),"replication changed")
    a,meta=load(verify.DISCOVERY)
    with verify.new_boards():
        b,other=load(SECOND)
    meta["sha256"]["strategy_v2/mini_fork_kernel.py"]=f.digest(f.ROOT/"mini_fork_kernel.py")
    require(all(meta[key]==other[key] for key in ("sha256","engine","planes","reference","device","dr_seed","arms")),
            "different runner or clock")
    clocks=match_clocks(a,b)
    studies={"discovery":a,"replication":b}
    return dict(schema=1,bootstrap=BOOT,primary="empty",reference="lag",clocks=clocks,
                sources=[f.digest(path/"finished.json") for path in (verify.DISCOVERY,SECOND)],
                studies={k:study(v) for k,v in studies.items()},shift=shifts(a,b)),list(board_rows(studies))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--save",type=Path)
    p.add_argument("--boards",type=Path)
    args=p.parse_args()
    paths=[p.resolve() for p in (args.save,args.boards) if p]
    require(len(set(paths))==len(paths) and all(not p.exists() and p.parent.is_dir() for p in paths),
            "need unused output paths")
    report,rows=audit()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as out:
            json.dump(report,out,indent=2,allow_nan=False)
            out.write("\n")
    if args.boards:
        with args.boards.open("x",encoding="utf8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(report["clocks"])
    for arm,z in report["shift"].items():
        print(arm,z)
        for name,s in report["studies"].items():
            u=s["arms"][arm]
            print(name,u["net"],u["min_removals_to_erase_sign"],u["different_opponents_same_side"])


if __name__=="__main__":
    main()
