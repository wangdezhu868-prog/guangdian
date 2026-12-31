"""Seeded paired PPO above a frozen population of response policies.

Independent sparse opportunities, scored by the same terminal return. The terminal match difference against the paired
baseline is a control variate. Advantage centering uses the batch mean.
Raw data and checkpoints are local, the final portable artifact is plain JSON.
"""
from argparse import ArgumentParser
from collections import Counter
import gc
import json
from pathlib import Path
from time import monotonic
if __name__=="__main__":
    # Budget the actual pre-import footprint, including the CUDA/Torch DLLs.
    from strategy_v2.mini_dispatch_gpu import check_resources
    print("before loading CUDA",check_resources(startup=True),flush=True)
import numpy as np
import torch
from . import ACTIONS, BASE, BOARDS, BUDGET, HOLDOUT, RERACK, ROLES, SEED, TRAIN, digest, signature
from .actor import Actor, WEIGHTS
from .options import Intervention
from .simulation import play,setup

RUN=BASE.parent/"runs"/"controller"
POOL=(*ROLES,"raid","raid","recall","self")
UPDATES=2
SIZE=24
MAX_SHARD=64


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8",newline="\n")
    temp.replace(path)


def launch(actor,seed,count,domain,gold,training,calibration=None):
    roles=POOL if training else ROLES
    offset=RERACK if gold else 0
    rng=np.random.default_rng(seed+offset+SEED) if training else None
    hook=Intervention(actor,rng,gold)
    gc.collect()
    torch.cuda.empty_cache()
    start=monotonic()
    raw=play(seed+offset,count,roles*2,domain,gold,hook,calibration)
    half=len(raw)//2
    for i,r in enumerate(raw):
        r.update(seed=r["actual_seed"]-offset,arm="baseline" if i<half else "v3")
        if i in hook.events:
            r.update(hook.events[i])
            if not gold and training and (False,i) in hook.options:
                r["experience"]=[[f.tolist(),m.tolist(),int(k)] for f,m,k in hook.options[False,i].transitions]
    print("period",seed,gold,len(raw),round(monotonic()-start,1),
          Counter(r["health"] for r in raw),Counter(v for r in raw[half:] for v in r.get("choices",[r.get("action")])),flush=True)
    return dict(domain=domain,phase="gold" if gold else "regular",rows=raw)


def outcome(reg,gold):
    r=reg if reg["winner"]>=0 else gold
    return float(r["side"]==r["winner"])


def train_head(x,masks,acts,adv,prior):
    """One-step episodic form of PPO-Clip, using full matches for returns."""
    x=torch.tensor(np.asarray(x),dtype=torch.float32,device="cuda")
    m=torch.tensor(masks,dtype=torch.bool,device=x.device)
    y=torch.tensor(acts,dtype=torch.long,device=x.device)
    r=torch.tensor(adv,dtype=x.dtype,device=x.device)
    w=torch.tensor(prior,device=x.device,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.025)
    def dist():
        return torch.distributions.Categorical(logits=(x@w).masked_fill(~m,-1.e8))
    old=dist().log_prob(y).detach()
    advantage=(r-r.mean())/(r.std(unbiased=False)+.001)
    for _ in range(6):
        d=dist()
        ratio=(d.log_prob(y)-old).exp()
        loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        loss=loss-.01*d.entropy().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w],.5)
        opt.step()
    return w.detach().cpu().tolist()


def update(model,regular,golden):
    r,g=regular["rows"],golden["rows"]
    n=len(r)//2
    pool=[[],[],[]]
    for j in range(n):
        k=n+j
        if len({(v["seed"],v["side"],v["role"]) for v in (r[j],g[j],r[k],g[k])})!=1:
            raise RuntimeError("crossed pair")
        healthy=all(r[i]["valid"] and (r[i]["winner"]>=0 or g[i]["valid"]) for i in (j,k))
        delta=outcome(r[k],g[k])-outcome(r[j],g[j])
        if healthy:
            pool[2].append(([1.],[True,True],r[k]["family"],delta))
        if healthy and "experience" in r[k]:
            pool[0].extend((*xp,delta) for xp in r[k]["experience"])
        # Independently played reracks provide dense supervision even if no draw.
        gap=outcome(g[k],g[k])-outcome(g[j],g[j])
        if g[j]["valid"] and g[k]["valid"]:
            pool[1].append(([1.],[True,True],int(g[k]["action"]==15),gap))
    print("PPO",[(len(rows),sum(v[-1] for v in rows)) for rows in pool],flush=True)
    if not all(len(p)>=4 for p in pool):
        raise RuntimeError("too few decisions")
    w=train_head(*zip(*pool[0]),model["weights"])
    gold=train_head(*zip(*pool[1]),[model["gold"]])[0]
    family=train_head(*zip(*pool[2]),[model["family"]])[0]
    print("controller",[(i,len(q),sum(q)) for i in (0,1)
                         for q in [[v[-1] for v in pool[2] if v[2]==i]]],family,flush=True)
    return dict(model,weights=w,gold=gold,family=family,completed=model["completed"]+1,
                transitions=model["transitions"]+[list(map(len,pool))])


TRANSFER="6421e3eaea72bfd5349b9e166b1594b89b64bd5f"
PARENT="f5b4be8cb24a94313e7b85579f9a33460e4e22cc282bedef1b8cdafbf2828efb"


def initial():
    """Warm-start from the committed four-round actor, never its evaluation rows."""
    import subprocess
    import hashlib
    data=subprocess.check_output(["git","show",TRANSFER+":src/match_runtime/policy/actor.json"],
                                 cwd=BASE,timeout=15)
    if hashlib.sha256(data).hexdigest()!=PARENT:
        raise RuntimeError("unexpected transfer model")
    prev=json.loads(data)
    return dict(prev,parent=PARENT,completed=0,transitions=[],family=[0.,0.])


def train(folder):
    protocol=folder/"training.json"
    if not protocol.exists():
        save(protocol,signature())
    if json.loads(protocol.read_bytes())!=signature():
        raise RuntimeError("training code changed")
    model=initial()
    for u in range(UPDATES):
        seed=TRAIN+1000*u
        dest=folder/f"update-{u}.json"
        if dest.exists():
            model=json.loads(dest.read_bytes())
            if model["completed"]!=u+1:
                raise RuntimeError("wrong checkpoint")
            continue
        periods=[]
        for gold in (True,False):
            path=folder/f"update-{u}-{'gold' if gold else 'regular'}.json"
            if not path.exists():
                save(path,launch(Actor(params=model),seed,SIZE,"random",gold,True))
            periods.append(json.loads(path.read_bytes()))
        model=update(model,periods[1],periods[0])
        save(dest,model)
    if not WEIGHTS.exists():
        save(WEIGHTS,model)
    elif digest(WEIGHTS)==PARENT:
        export=WEIGHTS.with_suffix(".export")
        save(export,model)
        export.replace(WEIGHTS)
    if json.loads(WEIGHTS.read_bytes())!=model:
        raise RuntimeError("export already exists with different weights")


def verify(folder,shard,calibration=None):
    if BOARDS%shard:
        raise ValueError("shard must divide board count")
    if not WEIGHTS.exists() or json.loads(WEIGHTS.read_bytes())["completed"]!=UPDATES:
        raise RuntimeError("freeze the completed actor before validation")
    actor=Actor()
    dest=folder/"paired"
    config=None
    if calibration:
        from ..calibration import load
        config=load(calibration)
    meta=dict(actor=digest(WEIGHTS),calibration=digest(calibration) if calibration else None,
              split=HOLDOUT,shard=shard,boards=BOARDS,roles=list(ROLES),rerack=RERACK,budget=BUDGET,
              sources=signature())
    protocol=dest/"protocol.json"
    if not protocol.exists():
        save(protocol,meta)
    if json.loads(protocol.read_bytes())!=meta:
        raise RuntimeError("paired protocol changed")
    for domain,first in HOLDOUT.items():
        for seed in range(first,first+BOARDS,shard):
            for gold in (True,False):
                path=dest/f"{domain}_{seed}_{'gold' if gold else 'regular'}.json"
                if not path.exists():
                    save(path,dict(launch(actor,seed,shard,domain,gold,False,config),actor=meta["actor"],
                                   protocol_sha256=digest(protocol)))
                if json.loads(path.read_bytes())["actor"]!=meta["actor"]:
                    raise RuntimeError("actor changed")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("train","verify","all"))
    parser.add_argument("--folder",type=Path,default=RUN)
    parser.add_argument("--shard",type=int,choices=(16,32,64),default=MAX_SHARD)
    parser.add_argument("--calibration",type=Path)
    args=parser.parse_args()
    setup(prechecked=True)
    if args.mode!="verify":
        train(args.folder)
    if args.mode!="train":
        verify(args.folder,args.shard,args.calibration)
