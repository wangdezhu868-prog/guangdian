"""Exploratory paired zone effects. Endpoints are positions, not inferred motives."""
from hashlib import sha256
import json
import torch
from strategy_v2.mind_net import OUT,labels,load_model,datasets


def paired(diff, board, mask):
    if not mask.any():
        return dict(n=0)
    d=diff[mask].double()
    rows=torch.stack([d,torch.ones_like(d)],1)
    # Include layouts with zero eligible rows, preserving board dependence.
    summary=rows.new_zeros((18,2))
    summary.index_add_(0,board[mask],rows)
    idx=torch.randint(18,(8192,18),device=d.device,generator=torch.Generator(device=d.device).manual_seed(663))
    count=summary[idx].sum(1)
    count=count[count[:,1]>0]
    bounds=torch.quantile(count[:,0]/count[:,1],count.new_tensor([.025,.975]))
    return dict(n=len(d),boards=int((summary[:,1]>0).sum()),difference=float(d.mean()),ci=bounds.tolist())


@torch.no_grad()
def run():
    base=OUT/"transfer"
    manifest=json.loads((base/"manifest.json").read_text("utf8"))
    assert manifest["layouts"]==18
    assert sha256((base/"data.pt").read_bytes()).hexdigest()==manifest["sha_data"]
    assert sha256((OUT/"model"/"ensemble.pt").read_bytes()).hexdigest()==manifest["sha256"]["strategy_v2/results/mind/model/ensemble.pt"]
    d=torch.load(base/"data.pt",weights_only=True,map_location="cuda")
    y,valid=labels(d)
    p,sd=load_model(OUT/"model")(d["history"])
    board=(d["board"]-manifest["first_seed"]).long()
    obs=d["history"][:,-1]
    x,off=obs[:,2]*3000,obs[:,3].abs()*1000
    guard=(x>=2080)&(off<580)
    away=x<1640
    end=d["outcome"][:,:,2,:2]
    home=(end[...,0]>2.18)&(end[...,1].abs()<.53)
    result=dict(scope="Post hoc 4.8s endpoint; not full game. All eligible snapshots including idle and repeated states.",
                sources=manifest["sha_data"])
    for name,action,label,eligible,outcome in (("draw",2,12,guard,~home),("recall",3,11,away,home)):
        # Conditions are evaluated from the common observation, never the branch future.
        z=p[:,action,2,label]-p[:,:2,2,label].amax(1)
        evidence=z>sd[:,action,2,label]
        cases={}
        for group,active in (("all",valid&eligible),("evidence",valid&eligible&evidence),
                             ("weak",valid&eligible&~evidence)):
            entry={}
            for kind,b in (("base",0),("direct",1)):
                a=outcome[:,action].int()
                ref=outcome[:,b].int()
                r=paired(a-ref,board,active)
                r.update(success=int(a[active].sum()),baseline=int(ref[active].sum()),
                         only_tactic=int(((a>ref)&active).sum()),only_ref=int(((ref>a)&active).sum()))
                entry[kind]=r
            cases[group]=entry
        result[name]=cases
    train,_=datasets(["randomized","normal"])
    prior=train[0][1][:,1:6,1,7].mean(0)
    target=y[:,1:6,1,7]
    advantage=((p[:,1:,1,7]-target)**2-(prior-target)**2).mean(1)
    rivals=manifest["opponents"]
    keep=(d["role"]!=rivals.index("mirror"))&(d["role"]!=rivals.index("defender"))
    result["without_mirror_defender"]=paired(advantage,board,valid&keep)
    (base/"effects.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    for name in ("draw","recall"):
        print(name,result[name]["all"]["direct"],result[name]["evidence"]["direct"])
    print(result["without_mirror_defender"])


if __name__=="__main__":
    run()
