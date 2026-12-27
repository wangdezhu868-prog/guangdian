"""Load the entire paired regulation archive. Replay selection from recorded sensor packets."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from strategy_v2 import mini_lane as p

ROOT=Path(__file__).resolve().parent
DEST=ROOT/"results/mini_lane/matches"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def parse(row):
    return {k:v if k in ("domain","role","arm","lane","end") else int(v) for k,v in row.items()}


def validate(r):
    check(r["valid"]==int(r["health"]==0) and r["winner"] in (-1,0,1)
          and r["delay"] in (0,1) and r["health"]>=0,"referee status")
    if r["valid"]:
        cmp=int(r["opponent"]>r["own"])
        check(r["winner"]==(-1 if r["opponent"]==r["own"] else (cmp^r["side"])) and
              all(0<=r[k]<=45 for k in ("own","opponent")),"winner differs from settled board")
        check(r["steps"]==24000 and r["delivered"]==800-r["delay"],"unexpected GMR coverage")
    check(all(0<=r[k]<=r["steps"]<=24000 for k in ("turns","risk","press","resets","ram","pin"))
          and 0<=r["carry"]<=r["controls"]<=p.TIMEOUT,"invalid counters")
    t=r["start"]
    check(-1<=t<p.END and r["first"]==r["changed"] and
          (r["first"]==-1 or t<=r["first"]<t+r["controls"]),"request before choice")
    check(r["return_ticks"]==-1 or 1<=r["return_ticks"]<=p.LOOK,"invalid return time")
    scores=[r[k] for k in ("before","other_before","after","other_after")]
    if t==-1:
        check(r["lane"]=="pass" and r["end"]=="none" and r["n"]==r["matched"]==0 and
              r["return_ticks"]==-1 and scores==[-1]*4,"unexpected opportunity")
    else:
        check(p.fresh(t) and 2<=r["matched"]<=r["n"]<=32 and r["n"]>=3 and
              all(0<=s<=45 for s in scores),"invalid opportunity")
        check(r["end"] in ("pass","done","rival","blind","timeout") and
              (r["end"]=="timeout")== (r["controls"]==p.TIMEOUT),"invalid exit")
    if r["lane"]=="pass":
        check(r["end"] in ("pass","none") and not r["controls"],"pass changed motion")
    else:
        check(int(r["lane"]) in p.LANES and r["end"]!="pass","unknown lane")


def validate_pair(group,obs):
    for r in group.values():
        validate(r)
    ref=group["whole"]
    check(len(group)==len(p.ARMS) and set(group)==set(p.ARMS) and ref["lane"]=="pass","missing arm")
    check(all(len({r[k] for r in group.values()})==1 for k in
              ("domain","seed","role","side","start","n","matched","delay","before","other_before")),
          "unaligned inputs")
    # Same target + same controller implies identical trajectory, including declined opportunities.
    equivalent={}
    for arm,r in group.items():
        z=dict(r,arm=None)
        check(equivalent.setdefault(r["lane"],z)==z,"identical lanes diverged")
    check(group["own"]["lane"]==group["repeat"]["lane"],"different duplicate")
    check((obs is None)==(ref["start"]<0),"missing observation")
    if obs is None:
        return
    car,cmd,items=[np.asarray([obs[k]],dtype=np.float32) for k in ("car","cmd","frame")]
    check(car.shape==(1,7) and cmd.shape==(1,2) and items.shape==(1,32,4)
          and all(np.isfinite(v).all() for v in (car,cmd,items)),"bad camera packet")
    ok,mask=p.eligible(car,cmd,items,np.array([ref["side"]]))
    hits=items[0,mask[0]]
    check(ok[0] and len(hits)==ref["n"] and obs["tick"]==ref["start"],"not eligible")
    decisions,n=p.recommend(car[0,0],ref["side"],hits)
    check(n==ref["matched"] and decisions["own"]!="pass" and
          all(group[k]["lane"]==v for k,v in decisions.items()),"candidate replay differs")


def verify_assets(folder=DEST):
    """Optional full local provenance check, including large non-distributed model weights."""
    m=read(folder/"finished.json")
    check(dict(m,files={})==read(folder/"protocol.json"),"protocol not final")
    for rel,expected in m["sha256"].items():
        base=ROOT.parent if rel.startswith(("strategy_v2/","rival_vision/","vision/")) else ROOT
        path=(base/rel).resolve()
        check(path.is_relative_to(ROOT.parent) and path.is_file() and digest(path)==expected,
              "missing or modified input "+rel)
    return len(m["sha256"])


def load(folder=DEST):
    m=read(folder/"finished.json")
    check(dict(m,files={})==read(folder/"protocol.json") and m["jobs"]==list(map(list,p.batches()))
          and m["size"]==p.SIZE and m["seconds"]==120 and m["dr_seed"]==3843 and m["wheel"]==.65
          and m["one_shot"] and m["look"]==p.LOOK and tuple(m["primary"])==p.PRIMARY and
          tuple(m["arms"])==p.ARMS and tuple(m["roles"])==p.ROLES,"different experiment")
    for key in ("mini_lane","mini_lane_gpu","mini_lane_motion","mini_whole","mini_gmr","mini_gmr_kernels",
                "mini_motion","mini_corridor","mini_kernels"):
        path=ROOT/(key+".py")
        check(m["sha256"]["strategy_v2/"+path.name]==digest(path),"changed "+key)
    check(set(m["files"])=={f"{d}_{s}.{ext}" for d,s in p.batches() for ext in ("csv","json")},
          "missing batch")
    pairs={}
    for domain,seed in p.batches():
        path=folder/f"{domain}_{seed}.csv"
        stamp=path.with_suffix(".json")
        meta=read(stamp)
        check(digest(stamp)==m["files"][stamp.name] and digest(path)==m["files"][path.name]==meta["sha256"],
              "bad batch hash")
        layout=p.keys(seed)
        with path.open(encoding="utf8",newline="") as f:
            rows=[parse(r) for r in csv.DictReader(f)]
        check(len(rows)==len(layout)*len(p.ARMS),"batch size")
        for j,(key,obs) in enumerate(zip(layout,meta["observations"],strict=True)):
            g=dict(zip(p.ARMS,rows[j::len(layout)],strict=True))
            full=(domain,*key)
            check(all((r["domain"],r["seed"],r["role"],r["side"],r["arm"])==(*full,arm)
                      for arm,r in g.items()) and full not in pairs,"wrong game order")
            validate_pair(g,obs)
            pairs[full]=g
    return pairs


def sample(keys,values):
    """Stratified paired bootstrap. Retain each board's actual number of healthy starts."""
    rng=np.random.default_rng(809143)
    totals=np.zeros(16384)
    denominators=np.zeros(16384)
    for d in p.START:
        boards=sorted({k[1] for k in keys if k[0]==d})
        if not boards:
            continue
        ids=[[i for i,k in enumerate(keys) if k[:2]==(d,s)] for s in boards]
        sums=np.array([np.sum(values[ix]) for ix in ids])
        counts=np.array(list(map(len,ids)))
        draw=rng.integers(len(ids),size=(len(totals),len(ids)))
        totals+=sums[draw].sum(axis=1)
        denominators+=counts[draw].sum(axis=1)
    return dict(mean=round(float(np.mean(values)),4),
                ci95=np.quantile(totals/denominators,[.025,.975]).round(4).tolist())


def won(r):
    return int(r["winner"]==r["side"])


def alert(r):
    return int(r["ram"]+r["pin"]+r["resets"]>0)


def metrics(r):
    opp=int(r["start"]>=0)
    return dict(win=won(r),draw=int(r["winner"]<0),loss=int(r["winner"]==1-r["side"]),
        own=r["own"],against=r["opponent"],margin=r["own"]-r["opponent"],alerts=alert(r),
        clean=won(r)*(1-alert(r)),risk=int(r["risk"]>0),press600=int(r["press"]>=120),
        triggered=opp,changed=int(r["first"]>=0),returned=int(r["return_ticks"]>=1),
        early_own=(r["after"]-r["before"])*opp,early_against=(r["other_after"]-r["other_before"])*opp)


def contrast(games,a,b):
    keys=list(games)
    x=[metrics(g[a]) for g in games.values()]
    y=[metrics(g[b]) for g in games.values()]
    def difference(k):
        return np.array([r[k]-s[k] for r,s in zip(x,y,strict=True)])
    v=difference("win")
    def split(index):
        return {str(k):int(v[[q[index]==k for q in keys]].sum()) for k in sorted({q[index] for q in keys})}
    margin=difference("margin")
    early=difference("early_own")-difference("early_against")
    return dict(added=int(sum(v>0)),lost=int(sum(v<0)),net=int(v.sum()),
                by_domain=split(0),by_rival=split(2),by_side=split(3),
                win_pp=sample(keys,100*v),score_diff=sample(keys,margin),
                clean_pp=sample(keys,100*difference("clean")),early_diff=sample(keys,early),
                early_positive=int(sum(early>0)),early_reversed=int(sum((early>0)&(margin<0))),
                different_lane=sum(g[a]["lane"]!=g[b]["lane"] for g in games.values()))


def report(folder=DEST):
    pairs=load(folder)
    good={k:g for k,g in pairs.items() if all(r["valid"] for r in g.values())}
    check(good,"no valid games")
    scores={}
    for arm in p.ARMS[:-1]:
        rows=[g[arm] for g in good.values()]
        totals=dict.fromkeys(metrics(rows[0]),0)
        for row in rows:
            for k,v in metrics(row).items():
                totals[k]+=v
        scores[arm]=dict(totals,exits=dict(Counter(r["end"] for r in rows)),
                         lanes=dict(Counter(r["lane"] for r in rows)))
    compare=[p.PRIMARY,("own","signed"),("own","center"),("own","strip"),
             ("strip","whole"),("signed","whole"),("center","whole")]
    comparisons={a+"-"+b:contrast(good,a,b) for a,b in compare}
    return dict(games=len(pairs)*len(p.ARMS),boards=len({k[:2] for k in pairs}),starts=len(pairs),
                common=len(good),health=dict(Counter(str(r["health"]) for g in pairs.values() for r in g.values())),
                valid_each={a:sum(g[a]["valid"] for g in pairs.values()) for a in p.ARMS},
                excluded=[list(k) for k in pairs if k not in good],arms=scores,compare=comparisons)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path,default=DEST)
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--verify-assets",action="store_true")
    args=cli.parse_args()
    if args.verify_assets:
        print("local input files verified",verify_assets(args.folder))
    result=report(args.folder)
    file=args.folder/"score.json"
    if args.save:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    check(result==read(file),"recount changed")
    print("paired starts",result["common"],result["health"])
    for k,r in result["arms"].items():
        print(k,r)
    print(result["compare"]["own-whole"])
