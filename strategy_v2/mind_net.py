"""Multi-head potential outcomes over *paired*, action-conditioned rollouts.

Models of other agents: https://proceedings.mlr.press/v97/jaques19a.html
Separate treatment heads: https://proceedings.mlr.press/v70/shalit17a.html
Labels include the base replay's spontaneous disagreement for an honest floor.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from strategy_v2.mind_features import ACTIONS,HISTORY,WIDTH,HORIZONS

OUT=Path(__file__).resolve().parent/"results"/"mind"
A=len(ACTIONS)
D=13


def cls(v):
    """Rival requested mean velocity, in our attacking frame (m/s)."""
    x,y=v.unbind(-1)
    return torch.where(x*x+y*y<.10**2,0,torch.where(x.abs()>y.abs(),
                       torch.where(x>0,1,2),torch.where(y<0,3,4)))


def labels(d):
    # outcome = rival x,y; score ours,theirs; risk ram,pin,deadlock; rival cmd x,y
    init=d["initial"][:,None,None,:]
    out=d["outcome"]
    diff=out[...,:7]-init
    move=cls(out[...,7:9])
    changed=move!=move[:,:1]
    risky=(diff[...,4:7].sum(-1)>0)
    margin=out[...,2]-out[...,3]
    progress=(diff[...,2]-diff[...,3])/10.
    retreat=(diff[...,0]>.37)&(out[...,0]>1.36)
    leave=((out[...,0]<2.18)|(out[...,1].abs()>.38))&(
           (diff[...,0]<-.26)|(diff[...,1].abs()>.25))
    y=torch.cat((F.one_hot(move,5).float(),diff[...,:2],
                 torch.stack((changed,risky,(margin.sign()+1)*.5,progress.clamp(-2.,2.),
                              retreat,leave),-1).float()),-1)
    ok=d["valid"].bool().all(1)&(diff[...,6]==0).all(dim=(1,2))&torch.isfinite(y).all(dim=(1,2,3))
    ok &= torch.isfinite(d["history"]).all(dim=(1,2)) & (d["history"][:,-1,6]>.5)
    return y,ok


class Reaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=nn.Sequential(nn.Linear(WIDTH,48),nn.LayerNorm(48),nn.SiLU())
        self.gru=nn.GRU(48,64,batch_first=True)
        self.mix=nn.Sequential(nn.Linear(112,96),nn.SiLU(),nn.Dropout(.09))
        self.base=nn.Linear(96,3*D)
        self.arm=nn.Linear(96,A*3*D)

    def forward(self,hist):
        e=self.frame(hist)
        h=self.gru(e)[0][:,-1]
        z=self.mix(torch.cat((h,e[:,-1]),-1))
        a=self.arm(z).reshape(-1,A,3,D)
        return self.base(z).reshape(-1,1,3,D)+a-a.mean(1,keepdim=True)


def decoded(x):
    return torch.cat((x[...,:5].softmax(-1),x[...,5:7],x[...,7:10].sigmoid(),
                      x[...,10:11],x[...,11:13].sigmoid()),-1)


class Predict(nn.Module):
    def __init__(self,models):
        super().__init__()
        self.members=nn.ModuleList(models)

    def forward(self,x):
        preds=torch.stack([decoded(m(x)) for m in self.members])
        mean=preds.mean(0)
        diff=preds-preds[:,:,:1]
        sd=((diff-diff.mean(0)).square().mean(0)+1e-8).sqrt()
        return mean,sd


def loss(x,y):
    y=y[:,:A]
    ce=-(x[...,:5].log_softmax(-1)*y[...,:5]).sum(-1).mean()
    binary=F.binary_cross_entropy_with_logits
    regression=F.smooth_l1_loss(x[...,5:7],y[...,5:7],beta=.20)
    paired=F.smooth_l1_loss(x[:,1:,:,10]-x[:,:1,:,10],y[:,1:,:,10]-y[:,:1,:,10],beta=.18)
    return (ce+regression+binary(x[:,1:,:,7],y[:,1:,:,7])+binary(x[...,8:10],y[...,8:10])+
            binary(x[...,11:13],y[...,11:13])+F.smooth_l1_loss(x[...,10],y[...,10],beta=.18)+.6*paired)


def _mean(v):
    return [round(a,5) for a in v.float().reshape(-1,3).mean(0).tolist()]


def brier(p,y):
    return _mean((p-y).square())


@torch.no_grad()
def metrics(model,x,y,prior):
    p,sd=model(x)
    q=y[:,:A]
    ref=q[:,0,:,:5].argmax(-1)
    measured=cls(x[:,-1,4:6]*.9)
    moves=q[...,0:5].argmax(-1)
    branches=p[:,1:,:,7]
    target=q[:,1:,:,7]
    ones=branches>.5
    return dict(n=len(x),cmd_accuracy=_mean(p[...,0:5].argmax(-1)==moves),
        natural_accuracy=_mean(p[:,0,:,:5].argmax(-1)==ref),
        persistence_accuracy=_mean(measured[:,None]==ref),
        no_history_accuracy=_mean(model(x[:,-1:].expand_as(x))[0][:,0,:,:5].argmax(-1)==ref),
        predicted_mm=_mean(torch.linalg.norm(p[...,5:7]-q[...,5:7],dim=-1)*1000.),
        static_mm=_mean(torch.linalg.norm(q[...,5:7],dim=-1)*1000.),
        spontaneous_replay_change=_mean(y[:,-1,:,7]),
        change_rate=_mean(target),change_brier=brier(branches,target),
        prior_brier=brier(prior[None,1:,:,7],target),
        change_precision=[round(z,4) for z in (((ones & (target>0)).sum((0,1)))/ones.sum((0,1)).clamp_min(1)).tolist()],
        change_called=_mean(ones),arm_impact={name:_mean(y[:,j,:,7]) for j,name in enumerate(ACTIONS[1:],1)},
        contact_brier=brier(p[...,8],q[...,8]),contact_prior_brier=brier(prior[None,:,:,8],q[...,8]),
        retreat_brier=brier(p[...,11],q[...,11]),leave_brier=brier(p[...,12],q[...,12]),
        progress_error=_mean((p[...,10]-q[...,10]).abs()*10.),
        contrast_error=_mean(((p[:,1:,:,10]-p[:,:1,:,10])-(q[:,1:,:,10]-q[:,:1,:,10])).abs()*10.),
        zero_contrast_error=_mean(((q[:,1:,:,10]-q[:,:1,:,10])).abs()*10.))


def datasets(names):
    from hashlib import sha256
    segments=[]
    sources={}
    for name in names:
        src=OUT/name/"data.pt"
        spec=json.loads((src.parent/"manifest.json").read_text(encoding="utf8"))
        sources[name]=sha256(src.read_bytes()).hexdigest()
        if spec["sha_data"]!=sources[name] or spec["arms"]!=list(ACTIONS):
            raise ValueError("Mismatched dataset")
        d=torch.load(src,weights_only=True,map_location="cuda")
        y,ok=labels(d)
        # Split by board, preserving all opponents, colors, actions and times.
        split=(d["board"]-spec["seed"])%8
        segments.append((d["history"][ok],y[ok],split[ok],d["board"][ok]))
    x,y,split,board=[torch.cat(v) for v in zip(*segments)]
    return [(x[m],y[m],board[m]) for m in (split>1,split==1,split==0)],sources


def train(names,out,epochs=36):
    from hashlib import sha256
    from time import monotonic
    import onnxruntime as ort
    import numpy as np
    if (out/"fit.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    parts,sources=datasets(names)
    (x,y,b),(xv,yv,_),(xt,yt,_)=parts
    if min(len(x),len(xv),len(xt))<10:
        raise ValueError("Insufficient complete counterfactuals")
    print("train/validation/blind",*[len(d[0]) for d in parts],flush=True)
    members=[]
    best_epochs=[]
    for seed in (6391,6392,6393):
        torch.manual_seed(seed)
        model=Reaction().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.002)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00012)
        best=1e10
        for epoch in range(epochs):
            model.train()
            for perm in torch.randperm(len(x),device=x.device).split(256):
                err=loss(model(x[perm]),y[perm])
                opt.zero_grad(set_to_none=True)
                err.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            scheduler.step()
            model.eval()
            with torch.no_grad():
                valid=float(loss(model(xv),yv))
            if valid<best:
                best=valid
                chosen=epoch+1
                weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(weights)
        members.append(model.eval())
        best_epochs.append(chosen)
        print("seed",seed,"epoch",chosen,"valid loss",round(best,4),flush=True)
    model=Predict(members).eval()
    prior=y[:,:A].mean(0)
    validation=metrics(model,xv,yv,prior)
    blind=metrics(model,xt,yt,prior)
    torch.save(model.state_dict(),out/"ensemble.pt")
    sample=xt[:1].contiguous()
    torch.onnx.export(model,sample,str(out/"opponent.onnx"),input_names=["history"],
                      output_names=["pred","spread"],opset_version=17,dynamo=False)
    session=ort.InferenceSession(str(out/"opponent.onnx"),providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref=model(xt[:64])
    ort_output=[session.run(None,{"history":row[None]}) for row in xt[:64].cpu().numpy()]
    maxerr=max(abs(a.cpu().numpy()-np.concatenate(z)).max() for a,z in zip(ref,zip(*ort_output)))
    if maxerr>1e-4 or not np.isfinite(maxerr):
        raise ValueError(maxerr)
    files=[Path(__file__),OUT.parents[1]/"mind_features.py",out/"ensemble.pt",out/"opponent.onnx"]
    log=dict(params=sum(p.numel() for p in model.parameters()),data=sources,entries=[len(d[0]) for d in parts],
             distinct_layouts=[int(torch.unique(d[2]).numel()) for d in parts],epochs=best_epochs,
             validation=validation,blind=blind,device=torch.cuda.get_device_name(),
             onnx_error=float(maxerr),seconds=round(monotonic()-start,2),
             sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in files})
    (out/"fit.json").write_text(json.dumps(log,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(blind))


def load_model(root):
    model=Predict([Reaction() for _ in range(3)]).cuda().eval()
    model.load_state_dict(torch.load(root/"ensemble.pt",map_location="cuda",weights_only=True))
    return model


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sources",nargs="+",default=["randomized","normal"])
    p.add_argument("--out",type=Path,default=OUT/"model")
    p.add_argument("--epochs",type=int,default=36)
    a=p.parse_args()
    train(a.sources,a.out,a.epochs)

