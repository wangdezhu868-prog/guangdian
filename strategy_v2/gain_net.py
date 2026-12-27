"""Supervised counterfactual advantages with the full set of paired futures.
Dueling decomposition, Wang et al. ICML 2016; DFP, ICLR 2017. Observable
inputs only. No TD bootstrap or inferred full-match reward from a short fork.
"""
from pathlib import Path
import json
from hashlib import sha256

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from strategy_v2.mind_net import labels,load_model,OUT as PREV

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"gain"
ARMS=("base","direct","draw","recall","deliver","cross")


def digest(p):return sha256(p.read_bytes()).hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


def sample():
    parts=[]
    orig=load_model(PREV/"model")
    for tag in ("normal","randomized","transfer"):
        meta=json.loads((PREV/tag/"manifest.json").read_text("utf8"))
        assert digest(PREV/tag/"data.pt")==meta["sha_data"]
        assert tuple(meta["arms"])==ARMS
        d=torch.load(PREV/tag/"data.pt",weights_only=True,map_location="cuda")
        _,ok=labels(d)
        x=d["history"][ok]
        b=d["board"][ok]
        split=torch.full_like(b,-1) if tag=="transfer" else (b-meta["first_seed"])%8
        end=d["outcome"][ok,:6]
        margin=end[...,2]-end[...,3]
        signed=(margin.sign()+1.)*.5
        contact=(end[...,4:7]>d["initial"][ok,None,None,4:7]).any(-1)
        score=margin.clamp(-20.,20.)/20.
        # Return at each time independent of who touched the last token.
        task=torch.stack((signed,score,contact.float()),-1)
        with torch.no_grad():
            forecasts=torch.cat([orig(h)[0] for h in x.split(384)])
        parts.append((x,forecasts,task,b,split,margin))
    return tuple(torch.cat(v) for v in zip(*parts))


def describe(hist,pred):
    return torch.cat([hist[:,-1],hist[:,-1]-hist[:,-4],pred.flatten(1)],1)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(298,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.22),
                               nn.Linear(112,72),nn.SiLU())
        self.adv=nn.Linear(72,54)
        self.value=nn.Linear(72,9)

    def forward(self,z):
        h=self.net(z)
        f=self.adv(h).reshape(-1,6,3,3)
        v=self.value(h).reshape(-1,1,3,3)
        return f-f.mean(1,keepdim=True),v


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets=nn.ModuleList(Head() for _ in range(4))
        self.register_buffer("mu",torch.zeros(1,298))
        self.register_buffer("std",torch.ones(1,298))

    def forward(self,hist,pred):
        z=((describe(hist,pred)-self.mu)/self.std).clamp(-4.,4.)
        heads=torch.stack([net(z)[0] for net in self.nets])
        mean=heads.mean(0)
        return mean,((heads-mean).square().mean(0)+1e-8).sqrt()


def objective(net,z,y):
    a,v=net(z)
    base=y.mean(1,keepdim=True)
    weight=y.new_tensor([1.,1.,.5])
    return ((a-(y-base)).square()*weight).mean()+.075*((v-base).square()*weight).mean()


def select_profile(scores,sd):
    # Use predicted relative lead/draw/loss at 4.8 s with a conservative
    # uncertainty penalty. Contact-exposed moves get a lower rank.
    return scores[:,:,2,0]-sd[:,:,2,0]-.5*scores[:,:,2,2]


def metrics(indices,s,sd,y,m,b):
    z=select_profile(s[indices],sd[indices])
    p=y[indices,:,-1,0]
    margin=m[indices,:,-1]
    q=z.argmax(1)
    ids=torch.arange(len(q),device=q.device)
    r=p[ids,q]-p[:,0]
    groups,g=b[indices].unique(return_inverse=True)
    rows=torch.zeros((len(groups),2),device=q.device)
    rows.index_add_(0,g,torch.stack([r,torch.ones_like(r)],1))
    sample=torch.randint(len(groups),(8192,len(groups)),device=q.device,generator=torch.Generator(device=q.device).manual_seed(5641))
    sims=rows[sample].sum(1)
    ci=torch.quantile(100*sims[:,0]/sims[:,1],r.new_tensor([.025,.975])).tolist()
    return dict(n=len(q),layouts=len(groups),picked=q.bincount(minlength=6).tolist(),base=float(p[:,0].mean()),
                selected=float(p[ids,q].mean()),delta_pp=float(100*r.mean()),ci=ci,
                gain=int((r>0).sum()),loss=int((r<0).sum()),
                score_delta=float((margin[ids,q]-margin[:,0]).mean()),
                oracle=float(p.amax(1).mean()),fixed=p.mean(0).tolist(),
                mse=float((s[indices,:,-1,0]-(p-p.mean(1,keepdim=True))).square().mean()),
                mse_zero=float((p-p.mean(1,keepdim=True)).square().mean()))


def train():
    torch.set_num_threads(2)
    torch.manual_seed(804)
    dst=OUT/"model"
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/"fit.json").exists():
        raise FileExistsError(dst)
    x,p,y,b,sp,m=sample()
    tr=torch.where(sp>1)[0]
    va=sp==1
    model=Ensemble().cuda()
    z=describe(x,p)
    model.mu.copy_(z[tr].mean(0))
    model.std.copy_(z[tr].std(0).clamp(min=.025))
    z=((z-model.mu)/model.std).clamp(-4.,4.)
    chosen=[]
    for k,net in enumerate(model.nets):
        torch.manual_seed(508+k)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.018)
        best=float("inf")
        for epoch in range(22):
            net.train()
            for i in tr[torch.randperm(len(tr),device=tr.device)].split(512):
                opt.zero_grad(set_to_none=True)
                objective(net,z[i],y[i]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                error=float(objective(net,z[va],y[va]))
                if error<best:
                    best=error
                    best_epoch=epoch+1
                    state={n:t.clone() for n,t in net.state_dict().items()}
        chosen.append(best_epoch)
        net.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        s,sd=model(x,p)
        data={n:metrics(mask,s,sd,y,m,b) for n,mask in (("validation",va),("internal",sp==0),("external",sp==-1))}
        torch.save(model.state_dict(),dst/"gain.pt")
        torch.onnx.export(model,(x[:1],p[:1]),str(dst/"gain.onnx"),input_names=["history","pred"],
                          output_names=["advantage","spread"],dynamo=False,opset_version=17)
        import onnxruntime as ort
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=1
        ses=ort.InferenceSession(str(dst/"gain.onnx"),cfg,providers=["CPUExecutionProvider"])
        errs=[]
        for i in torch.where(sp==-1)[0][:48].tolist():
            inputs={"history":x[i:i+1].cpu().numpy(),"pred":p[i:i+1].cpu().numpy()}
            errs.extend(float(np.abs(a-b0[i:i+1].cpu().numpy()).max()) for a,b0 in zip(ses.run(None,inputs),(s,sd)))
    assert max(errs)<1e-5
    data.update(selected=chosen,device=torch.cuda.get_device_name(),params=sum(t.numel() for t in model.parameters()),
                onnx_max_error=max(errs),actions=ARMS,weights=digest(dst/"gain.pt"),onnx=digest(dst/"gain.onnx"),
                reaction=digest(PREV/"model"/"ensemble.pt"),source=digest(Path(__file__)))
    save(dst/"fit.json",data)
    print(data["internal"],data["external"])


def load():
    dst=OUT/"model"
    spec=json.loads((dst/"fit.json").read_text("utf8"))
    assert digest(dst/"gain.pt")==spec["weights"] and digest(PREV/"model"/"ensemble.pt")==spec["reaction"]
    net=Ensemble().cuda().eval()
    net.load_state_dict(torch.load(dst/"gain.pt",weights_only=True,map_location="cuda"))
    return net


if __name__=="__main__":
    train()
