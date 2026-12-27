"""Deep Sets + recurrent Direct Future Prediction using observed option rollouts.

Zaheer et al. https://arxiv.org/abs/1703.06114
Dosovitskiy & Koltun https://github.com/isl-org/DirectFuturePrediction
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn
import torch.nn.functional as F

from strategy_v2.flow_arena import OUT, TRAIN, digest
from strategy_v2.flow_features import C, D
from strategy_v2.paired_review import save

OFFSETS = (4,16,30)  # seconds = steps x 0.3
H = 96


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.scene = nn.Sequential(nn.Linear(C,96),nn.LayerNorm(96),nn.SiLU())
        self.rnn = nn.GRU(144,H)
        self.state = nn.Linear(H,6)
        self.expectation = nn.Linear(H,15)
        self.advantages = nn.Sequential(nn.Linear(H,H),nn.SiLU(),nn.Linear(H,90))

    def forward(self, p, c, h):
        tokens = self.item(p)*p[..., -1:]
        z = torch.cat([self.scene(c), tokens.sum(-2)/5.,tokens.amax(-2)],-1)
        o,h = self.rnn(z,h)
        raw = self.state(o)
        now = torch.cat([F.softplus(raw[...,:2])*10.,raw[...,2:4].sigmoid(),
                         raw[...,4:5].sigmoid(), raw[...,5:6].tanh()], -1)
        adv = self.advantages(o).reshape(*o.shape[:-1],6,15)
        pred = self.expectation(o).unsqueeze(-2) + adv-adv.mean(-2,keepdim=True)
        pred = pred.reshape(*o.shape[:-1],6,3,5)
        future = torch.cat([F.softplus(pred[...,:2])*10.,pred[...,2:].sigmoid()], -1)
        return now, future, h


class Step(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,pieces,context,hidden):
        state,values,h = self.model(pieces.unsqueeze(0),context.unsqueeze(0),hidden)
        return state[0],values[0],h


def load_data(root, names):
    parts=[]
    for name in names:
        src = root/name/"data.pt"
        info = json.loads((src.parent/"manifest.json").read_text("utf8"))
        if info["data_sha256"] != digest(src):
            raise ValueError(src)
        d=torch.load(src,map_location="cuda",weights_only=True)
        parts.append({k:d[k] for k in ("pieces","context","action","measure")})
    return {k:torch.cat([d[k] for d in parts],1) for k in parts[0]}


def labels(d):
    m=d["measure"]
    a=d["action"].long()
    def target(meas):
        return torch.stack([meas[...,0],meas[...,1],(meas[...,0]>meas[...,1]).float(),
                            (meas[...,0]<meas[...,1]).float()], -1)
    d["state"]=target(m)
    d["rival"]=m.roll(-4,0)[...,3:]
    d["seen"]=d["context"][...,148].roll(-4,0)>.5
    d["seen"][-4:]=False
    block=(a!=a.roll(1,0)).int().cumsum(0)
    targets, keep = [],[]
    for offset in OFFSETS:
        later=m.roll(-offset,0)
        crash=(later[...,2]>m[...,2]).float()
        targets.append(torch.cat([target(later),crash[...,None]],-1))
        # Require the same high level instruction throughout the target period.
        ok=block==block.roll(1-offset,0)
        ok[-offset:]=False
        keep.append(ok)
    d["valid"]=torch.stack(keep,-1)
    d["targets"]=torch.stack(targets,-2)
    return d


def losses(pred, truth):
    score=F.smooth_l1_loss(pred[...,:2]/10.,truth[...,:2]/10.,beta=.25,reduction="none").sum(-1)
    return score+(pred[...,2:]-truth[...,2:]).square().sum(-1)


def batch_loss(d, now, future, index):
    active=d["action"][index].long()
    chosen=future.gather(2,active[...,None,None,None].expand(-1,-1,1,3,5)).squeeze(2)
    keep=d["valid"][index]
    future_loss=(losses(chosen,d["targets"][index])*keep).sum()/keep.sum().clamp_min(1)
    state_loss=losses(now[...,:4],d["state"][index]).mean()
    rival_loss=((now[...,4:]-d["rival"][index]).square().sum(-1)*d["seen"][index]).mean()
    return future_loss + .8*state_loss+4.*rival_loss


@torch.no_grad()
def validate(model,d,ablation="full"):
    model.eval()
    p,c=d["pieces"].float(),d["context"].float()
    if ablation=="no_tokens":
        p=torch.zeros_like(p)
    if ablation=="no_rival":
        c=c.clone()
        c[:,:,22:34]=0
        c[:,:,148:150]=0
    if ablation=="no_history":
        now,fut,_=model(p.flatten(0,1).unsqueeze(0),c.flatten(0,1).unsqueeze(0),None)
        now,fut=now.view(*c.shape[:2],6),fut.view(*c.shape[:2],6,3,5)
    else:
        now,fut,_=model(p,c,None)
    truth=d["state"]
    base=c[...,3:5]*15.
    pos=torch.stack((c[...,10]+c[...,23],c[...,11]+2*c[...,24]),-1)
    def error(x):
        dev=(x-d["rival"])*c.new_tensor([3000.,1000.])
        return float(dev.norm(dim=-1)[d["seen"] & (d["context"][...,22]>.5)].mean())
    def mae(a,b):
        return [round(float(v),4) for v in (a-b).abs().mean((0,1))]
    zero=(base[...,0]==0.) & (truth[...,0]>0.) & (c[...,10]<.17) & (c[...,11].abs()<.27)
    return dict(loss=float(batch_loss(d,now,fut,slice(None))), score_mae=mae(now[...,:2],truth[...,:2]),
                tracker_mae=mae(base,truth[...,:2]), rival_mm=error(now[...,4:]), stationary_mm=error(pos),
                blind_positive_samples=int(zero.sum()), blind_detected=int(((now[...,0]>=1.)&zero).sum()),
                lead_brier=float((now[...,2]-truth[...,2]).square().mean()))


def train(root,epochs):
    torch.manual_seed(4317)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    if (root/"model.pt").exists():
        raise FileExistsError("Choose a fresh experiment directory")
    train_names=list(TRAIN)[:-1]
    d=labels(load_data(root,train_names))
    val=labels(load_data(root,["validation"]))
    model=Predictor().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0003,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00025)
    print("parameters",sum(p.numel() for p in model.parameters()),"valid targets",d["valid"].sum((0,1)).tolist())
    start=monotonic()
    history=[]
    best=float("inf")
    for epoch in range(epochs):
        model.train()
        all_loss=[]
        # Ordered 40-step sequences. Carry memory across chunks, truncate gradients only.
        for perm in torch.randperm(d["action"].shape[1],device="cuda").split(64):
            h=None
            for t in range(0,400,40):
                ix=(slice(t,t+40),perm)
                now,fut,h=model(d["pieces"][ix].float(),d["context"][ix].float(),h)
                h=h.detach()
                loss=batch_loss(d,now,fut,ix)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                all_loss.append(loss.detach())
        scheduler.step()
        stats=validate(model,val)
        stats.update(epoch=epoch+1,train_loss=float(torch.stack(all_loss).mean()))
        history.append(stats)
        print(epoch+1,round(stats["loss"],4),stats["score_mae"],round(stats["rival_mm"],1),
              round(monotonic()-start,2),flush=True)
        if stats["loss"]<best:
            best=stats["loss"]
            chosen=epoch+1
            torch.save(model.state_dict(),root/"model.pt")
    model.load_state_dict(torch.load(root/"model.pt",weights_only=True))
    metrics={k:validate(model,val,k) for k in ("full","no_tokens","no_history","no_rival")}
    export=Step(model.eval())
    sample=(val["pieces"][0,:1].float(),val["context"][0,:1].float(),torch.zeros(1,1,H,device="cuda"))
    torch.onnx.export(export,sample,str(root/"flow.onnx"),input_names=["pieces","context","hidden"],
                      output_names=["now","future","memory"],opset_version=17,dynamo=False)
    save(root/"fit.json",dict(chosen=chosen, history=history, validation=metrics,
         params=sum(p.numel() for p in model.parameters()), model_sha256=digest(root/"model.pt"),
         onnx_sha256=digest(root/"flow.onnx"),source=digest(Path(__file__)),device=torch.cuda.get_device_name(),
         inputs={name:digest(root/name/"manifest.json") for name in TRAIN}))
    print(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    train(a.root,a.epochs)
