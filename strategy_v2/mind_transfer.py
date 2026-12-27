"""Evaluate frozen responses on engines outside the feint training pool."""
from argparse import Namespace
from time import monotonic
import json
import torch
import warp as wp
from strategy_v2.feint_arena import config,digest,save,RIVALS,ROOT
from strategy_v2.mind_arena import OUT,MindGames,HORIZONS,ACTIONS
from strategy_v2.mind_net import labels,load_model,metrics,datasets

TAG="transfer"
DST=OUT/TAG
TIMES=(134,178,226,302,412)
ARGS=Namespace(seed=16400000,layouts=18,dr=True,name=TAG)


@torch.no_grad()
def collect():
    args=ARGS
    DST.mkdir(exist_ok=True)
    pairs=[("read",r) for r in RIVALS]
    meta=config(args,pairs)
    meta.update(times=TIMES,arms=ACTIONS,horizons=HORIZONS,external=True,
                primary="command change Brier vs original training prior, 3 seconds, new controllers")
    for f in ("mind_arena","mind_net","mind_transfer","mind_features","results/mind/model/ensemble.pt"):
        path=f if f.endswith(".pt") else f+".py"
        meta["sha256"]["strategy_v2/"+path]=digest(ROOT/path)
    save(DST/"manifest.json",meta)
    n=2*len(pairs)*args.layouts
    start=monotonic()
    g=MindGames(n,shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
        g.init(args,pairs,external=True)
        assert (g.code[2*g.idx+1-g.side]==-1).all()
        records=[]
        tick=0
        for t in TIMES:
            for j in range(tick,t):
                g.tick(j)
            tick=t
            initial=g.telemetry()
            snap=g.snapshot()
            outcomes=[]
            validity=[]
            for a in (*range(len(ACTIONS)),0):
                g.rewind(t,snap)
                h,y,valid=g.branch(t,a)
                if not outcomes:
                    history=h
                elif not torch.equal(h,history):
                    raise ValueError("Mismatched intervention inputs")
                outcomes.append(y)
                validity.append(valid)
            g.rewind(t,snap)
            del snap
            row=dict(history=history,initial=initial,outcome=torch.stack(outcomes,1),
                     valid=torch.stack(validity,1),board=(g.idx//2)%args.layouts+args.seed,
                     role=g.idx//(2*args.layouts),tick=torch.full_like(g.idx,t))
            records.append({k:v.cpu() for k,v in row.items()})
            print(TAG,t,round(monotonic()-start,2),flush=True)
        torch.save({k:torch.cat([r[k] for r in records]) for k in records[0]},DST/"data.pt")
        meta.update(sha_data=digest(DST/"data.pt"),seconds=round(monotonic()-start,2),worlds=n)
        save(DST/"manifest.json",meta)


@torch.no_grad()
def evaluate():
    info=json.loads((DST/"manifest.json").read_text(encoding="utf8"))
    assert info["sha_data"]==digest(DST/"data.pt")
    for k,w in info["sha256"].items():
        assert digest(ROOT.parent/k)==w,k
    data=torch.load(DST/"data.pt",weights_only=True,map_location="cuda")
    y,ok=labels(data)
    assert not set(info["opponents"]).difference(RIVALS)
    parts,hashes=datasets(["randomized","normal"])
    fit=json.loads((OUT/"model"/"fit.json").read_text(encoding="utf8"))
    assert fit["data"]==hashes
    assert not set(data["board"].tolist()).intersection(torch.cat([d[2] for d in parts]).tolist())
    prior=parts[0][1][:,:6].mean(0)
    net=load_model(OUT/"model")
    score=metrics(net,data["history"][ok],y[ok],prior)
    other={}
    for i,r in enumerate(RIVALS):
        rows=ok&(data["role"]==i)
        other[r]=metrics(net,data["history"][rows],y[rows],prior)
    # Layout bootstrap for the prespecified paired change-probability score.
    pred=net(data["history"])[0][:,1:,1,7]
    target=y[:,1:6,1,7]
    diff=((pred-target).square()-(prior[None,1:,1,7]-target).square()).mean(1)
    totals=torch.zeros((info["layouts"],2),device="cuda",dtype=torch.float64)
    totals.index_add_(0,(data["board"][ok]-info["seed"]).long(),torch.stack([diff[ok],ok[ok].float()],1).double())
    idx=torch.randint(len(totals),(8192,len(totals)),device="cuda",generator=torch.Generator(device="cuda").manual_seed(1967))
    sums=totals[idx].sum(1)
    ci=torch.quantile(sums[:,0]/sums[:,1],sums.new_tensor([.025,.975])).tolist()
    result=dict(primary=info["primary"],raw=len(ok),delta=float(diff[ok].mean()),ci=ci,pooled=score,rivals=other)
    save(DST/"transfer.json",result)
    print(len(ok),score["n"],result["delta"],ci,score["natural_accuracy"],score["persistence_accuracy"])


if __name__=="__main__":
    if not (DST/"data.pt").exists():
        collect()
    evaluate()
