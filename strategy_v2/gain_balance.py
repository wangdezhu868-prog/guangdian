"""Prospective, balanced-slot two-arm replication. Never modify the original trial."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import warp as wp
from strategy_v2.gain_arena import Match,config,check,golden,save,digest,OUT,PLAN,RIVALS

FOLDER=OUT/"balanced"
SPEC=FOLDER/"plan.json"
DOMAINS={"balanced_std":(16630000,False),"balanced_dr":(16640000,True)}
N=24

def protocol():
    check()
    p=dict(n=N,rivals=RIVALS,domains=DOMAINS,arms=["read","gain"],source=digest(Path(__file__)),
           model_plan=digest(PLAN),criterion="Difference in final wins, shared PPO golden. Keep both colors or neither. Resample layouts within domain, 16384 draws. Require lower 95% bound >0. Risk and regulation secondary. No pooling with earlier trials.",
           split="First half assignments, opponent/board/side, 1=gain. Other half complementary.",assignments={})
    rng=np.random.default_rng(292016)
    for k in DOMAINS:
        place=np.stack([rng.permutation(N)%2 for _ in RIVALS])
        p["assignments"][k]=np.stack([place,1-place],2).tolist()
    return json.loads(json.dumps(p))

@torch.no_grad()
def run(tag):
    p=protocol()
    if tag=="freeze":
        FOLDER.mkdir(exist_ok=True)
        if SPEC.exists(): raise FileExistsError(SPEC)
        save(SPEC,p)
        print("preregistered",digest(SPEC))
        return
    assert p==json.loads(SPEC.read_text("utf8"))
    path=FOLDER/tag
    path.mkdir(exist_ok=True)
    if (path/"games.json").exists():raise FileExistsError(path)
    seed,dr=DOMAINS[tag]
    pairs=[("read",o) for o in RIVALS]*2
    args=argparse.Namespace(seed=seed,layouts=N,dr=dr,name=tag)
    meta=config(args,pairs)
    meta.update(plan=digest(SPEC),primary=p["criterion"],order="two duplicate blocks. Policy given by assignment in plan, not pair placeholder read. Each block opponent/board/side.")
    size=len(pairs)*N*2
    gold={k:v[:size] for k,v in golden(tag,meta,seed,N,dr).items()}
    assert len(gold["winner"])==size
    save(path/"manifest.json",meta)
    g=Match(size,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.setup(args,pairs,True)
        z=torch.tensor(p["assignments"][tag],device=g.device).flatten()
        g.profiles.copy_(torch.cat([z,1-z]))
        q=wp.to_torch(g.arena.data.qpos)
        assert torch.equal(q[:size//2],q[size//2:]) and torch.equal(g.side[:size//2],g.side[size//2:])
        start=monotonic()
        for t in range(g.arena.max_control_steps):
            g.tick(t)
            if t%200==199:
                torch.cuda.synchronize()
                print(tag,t+1,round(monotonic()-start,1),flush=True)
        res=g.result(gold)
        res.update(assignment=g.profiles,side=g.side,memory=g.memory)
        data={k:v.tolist() for k,v in res.items()}
        data["seconds"]=round(monotonic()-start,2)
        data["manifest"]=digest(path/"manifest.json")
        save(path/"games.json",data)
        print(tag,size,int((res["points"]>=0).sum()),data["seconds"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("freeze",*DOMAINS))
    run(parser.parse_args().tag)
