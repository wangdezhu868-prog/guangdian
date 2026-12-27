"""Exploratory policy learning with both alternatives observed in simulation.

Agarwal et al., ICML 2014: cost-sensitive classification reduction.
https://www.pywhy.org/EconML/_autosummary/econml.policy.PolicyTree.html
Keep direct as the zero-increment action. No inverse weights are necessary
because each simulator fork has both outcomes. No deployment use.
"""
import json
from hashlib import sha256
import torch
from torch import nn
from strategy_v2.mind_net import OUT,labels,load_model

DEST=OUT/"uplift"


def interval(x, ids):
    u,index=ids.unique(return_inverse=True)
    a=torch.stack((x,torch.ones_like(x)),1).double()
    rows=a.new_zeros((len(u),2))
    rows.index_add_(0,index,a)
    draws=torch.randint(len(u),(8192,len(u)),device=x.device,generator=torch.Generator(device=x.device).manual_seed(325))
    outcome=rows[draws].sum(1)
    delta=outcome[:,0]/outcome[:,1].clip(min=1)
    return (100*torch.quantile(delta,delta.new_tensor([.025,.975]))).tolist()


def assess(score,cut,d,board):
    use=score>cut
    return dict(n=len(d),tactic=int(use.sum()),gained=int((use&(d>0)).sum()),
                lost=int((use&(d<0)).sum()),net=int((d*use).sum()),oracle=int((d>0).sum()),
                pp=float((d*use).float().mean()*100),ci=interval(d*use,board))


def dataset():
    parts=[]
    reaction=load_model(OUT/"model")
    for tag in ("randomized","normal","transfer"):
        folder=OUT/tag
        meta=json.loads((folder/"manifest.json").read_text("utf8"))
        assert sha256((folder/"data.pt").read_bytes()).hexdigest()==meta["sha_data"]
        data=torch.load(folder/"data.pt",map_location="cuda",weights_only=True)
        _,valid=labels(data)
        b=data["board"][valid]
        h=data["history"][valid]
        with torch.no_grad():
            p,sd=reaction(h)
            # Frozen history encoder. The outcome tensor below only defines labels.
            enc=torch.cat([m.gru(m.frame(h))[0][:,-1] for m in reaction.members],1)
        x=torch.cat([h[:,-1],enc,p[:,:4,2].flatten(1)],1)
        pos=data["outcome"][valid,:,2,:2]
        home=((pos[...,0]>2.18)&(pos[...,1].abs()<.53)).float()
        split=torch.full_like(b,-1) if tag=="transfer" else (b-meta["first_seed"])%8
        parts.append((x,b,home,split))
    return [torch.cat(v,0) for v in zip(*parts)]


def fit(x,board,home,split,kind):
    draw=kind=="draw"
    # Eligibility known at the fork. Reward is the paired end-zone advantage.
    active=((x[:,2]*3000>=2080)&(x[:,3].abs()<.58)) if draw else (x[:,2]*3000<1640)
    d=(home[:,1]-home[:,2] if draw else home[:,3]-home[:,1])[active]
    x,b,s=x[active],board[active],split[active]
    tr=s>1
    va=s==1
    mean=x[tr].mean(0)
    scale=x[tr].std(0).clamp(min=.05)
    x=((x-mean)/scale).clamp(-5,5)
    scores=[]
    states=[]
    for seed in (801,802,803):
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,2)).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        y=(d>0).long()
        idx=torch.where(tr & (d!=0))[0]
        # Even if overfit, choose epochs on validation labels only.
        best=float("inf")
        for epoch in range(30):
            net.train()
            for i in idx[torch.randperm(len(idx),device=x.device)].split(128):
                loss=nn.functional.cross_entropy(net(x[i]),y[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v=va&(d!=0)
                valid=float(nn.functional.cross_entropy(net(x[v]),y[v]))
                if valid<best:
                    best=valid
                    state={k:z.clone() for k,z in net.state_dict().items()}
        net.load_state_dict(state)
        states.append(state)
        with torch.no_grad():
            scores.append(net(x).softmax(1)[:,1])
    prob=torch.stack(scores).mean(0)
    # Conservative tie-break. A threshold of 1 allows all-direct abstention.
    cuts=[1.,.7,.6,.55,.5,.45,.4,.3,0.]
    cut=max(cuts,key=lambda t:int((d[va]*(prob[va]>t)).sum()))
    result=dict(threshold=cut,train_n=int(tr.sum()),informative=int((tr&(d!=0)).sum()))
    for label,m in (("validation",va),("internal",s==0),("external",s<0)):
        result[label]={k:assess(prob[m],v,d[m],b[m]) for k,v in
                       (("fixed",.5),("chosen",cut),("always",0.))}
    torch.save(dict(models=states,threshold=cut,mean=mean,scale=scale),DEST/(kind+".pt"))
    return result


def main():
    DEST.mkdir(exist_ok=True)
    x=dataset()
    results={k:fit(*x,k) for k in ("draw","recall")}
    for name,r in results.items():
        print(name,r["informative"],r["threshold"],r["internal"]["chosen"],r["external"]["chosen"])
    results.update(scope="Exploratory after inspection, conditional win if alternatives disagree, not a match win probability.",
                   frozen=sha256((OUT/"model"/"ensemble.pt").read_bytes()).hexdigest(),
                   device=torch.cuda.get_device_name())
    (DEST/"fit.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
