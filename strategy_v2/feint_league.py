"""Freeze finite PSRO strategies before evaluation on external seeds."""
import argparse
import json
from pathlib import Path

import torch
import warp as wp

from strategy_v2.feint_arena import (Games, OUT, ROOT, POOL, RIVALS, config, code, digest,
                                     gold_data, save)
from strategy_v2.feint_meta import solve


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def freeze():
    dst=OUT/"league.json"
    if dst.exists():
        raise FileExistsError(dst)
    k=len(POOL)
    data=dict(arms=POOL,domains={},files={})
    mats=[]
    for folder in ("pool","pool_dr"):
        root=OUT/folder
        m=read(root/"manifest.json")
        games=read(root/"games.json")
        for src in (root/"manifest.json",root/"games.json",ROOT/"feint_meta.py",Path(__file__)):
            data["files"][src.relative_to(ROOT).as_posix()]=digest(src)
        if m["sha256"]["strategy_v2/feint_plan.py"]!=digest(ROOT/"feint_plan.py"):
            raise ValueError("Pool plan changed")
        p=torch.tensor(games["points"],device="cuda").reshape(-1,m["layouts"],2)
        good=(p>=0).all(-1)
        x=torch.where(good,p.mean(-1),float("nan")).nanmean(-1)
        matrix=torch.full((k,k),.5,device="cuda",dtype=torch.float64)
        assert len(m["pairs"])==k*(k-1)//2
        for a,(u,v) in enumerate(m["pairs"]):
            i,j=POOL.index(u),POOL.index(v)
            matrix[i,j],matrix[j,i]=x[a],1.-x[a]
        mats.append(matrix)
        data["domains"][folder]=dict(matrix=matrix.tolist(),matches=int(good.sum())*2,
                                       mean_vs_others=((matrix.sum(1)-.5)/(k-1)).tolist())
    game=torch.stack(mats).mean(0)
    data.update(matrix=game.tolist(),solver=solve(game),mean_vs_others=((game.sum(1)-.5)/(k-1)).tolist(),
                primary="read vs bank",secondary=["read vs direct","mix vs bank"],
                test=["test","test_dr"],test_arms=["bank","direct","read","mix"],
                sampling="one independent categorical draw per opponent-board pair, same for both colors",
                plan_hash=digest(ROOT/"feint_plan.py"))
    save(dst,data)
    print("Weights",dict(zip(POOL,data["solver"]["mixture"])),flush=True)


@torch.no_grad()
def test(tag):
    from time import monotonic
    start=monotonic()
    league=read(OUT/"league.json")
    if tag not in league["test"] or league["plan_hash"]!=digest(ROOT/"feint_plan.py"):
        raise ValueError(tag)
    gold=read(OUT/(tag+"_gold")/"manifest.json")
    args=argparse.Namespace(seed=gold["first_seed"],layouts=gold["layouts"],dr=gold["dr"],arms=league["test_arms"])
    pairs=[(a,b) for a in args.arms for b in RIVALS]
    n=2*args.layouts*len(RIVALS)
    out=OUT/tag
    out.mkdir(parents=True,exist_ok=True)
    if (out/"games.json").exists():
        raise FileExistsError(out)
    m=config(args,pairs)
    m.update(league=digest(OUT/"league.json"),primary=league["primary"])
    m["sha256"]["strategy_v2/feint_league.py"]=digest(Path(__file__))
    gold=gold_data(tag,args,m)
    # Assign before observations, independent of color, rival behavior and score.
    gen=torch.Generator(device="cuda").manual_seed(31977+int(args.dr))
    w=torch.tensor(league["solver"]["mixture"],device="cuda",dtype=torch.float64)
    ids=torch.multinomial(w,n//2,replacement=True,generator=gen).repeat_interleave(2)
    m["mix_choice"]=[POOL[i] for i in ids.tolist()]
    save(out/"manifest.json",m)
    g=Games(len(pairs)*args.layouts*2,shared_localization=True)
    print(tag,g.n,"worlds",m["device"],flush=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        g.code[g.player[-n:]]=ids.int()
        g.assign()
        for t in range(g.arena.max_control_steps):
            g.tick(t)
            if t%160==159:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),"s",flush=True)
        results={k:v.tolist() for k,v in g.result(gold).items()}
        results["seconds"]=round(monotonic()-start,2)
        save(out/"games.json",results)
        print("Finished",tag,results["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","test","test_dr"])
    a=p.parse_args()
    freeze() if a.action=="freeze" else test(a.action)
