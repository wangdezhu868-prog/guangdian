"""Opponent zone forecasting. A proxy for subgoals, not labels of mental state.

Inspired by NeurIPS 2024 Opponent Modeling based on Subgoal Inference.
The supervision here is the referee's actual next zone using fixed geometry.
"""
import json
from hashlib import sha256
import torch
from torch import nn
import torch.nn.functional as F
from strategy_v2.mind_net import OUT,load_model,labels

GOALS=["hold_home","recover_home","pressure_our_goal","open_play"]


def zones(d):
    pos=d["outcome"][:,:6,:,:2]
    x,y=pos.unbind(-1)
    start=(d["initial"][:,0]>2.18)&(d["initial"][:,1].abs()<.53)
    home=(x>2.18)&(y.abs()<.53)
    press=(x<.82)&(y.abs()<.53)
    return torch.where(home,torch.where(start[:,None,None],0,1),torch.where(press,2,3))


class Intent(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(8*32+6*3*13,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.15),
                                nn.Linear(128,72))

    def logits(self,hist,cmd):
        x=torch.cat((hist.flatten(1),cmd.flatten(1)),1)
        return self.head(x).reshape(-1,6,3,4)

    def forward(self,hist,cmd):
        return torch.softmax(self.logits(hist,cmd),-1)


def training():
    import onnxruntime as ort
    import numpy as np
    torch.manual_seed(644)
    dst=OUT/"intent"
    dst.mkdir(exist_ok=True)
    if (dst/"fit.json").exists():
        raise FileExistsError(dst)
    model=load_model(OUT/"model")
    segments=[]
    for tag in ("randomized","normal"):
        folder=OUT/tag
        meta=json.loads((folder/"manifest.json").read_text("utf8"))
        data=torch.load(folder/"data.pt",weights_only=True,map_location="cuda")
        y,ok=labels(data)
        hist=data["history"][ok]
        with torch.no_grad():
            cmd=torch.cat([model(x)[0] for x in hist.split(512)])
        segments.append((hist,cmd,zones(data)[ok],(data["board"][ok]-meta["seed"])%8))
    x,p,z,split=[torch.cat(a) for a in zip(*segments)]
    tr=torch.where(split>1)[0]
    va=split==1
    te=split==0
    net=Intent().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    best=float("inf")
    for epoch in range(28):
        net.train()
        for b in tr[torch.randperm(len(tr),device=x.device)].split(512):
            opt.zero_grad(set_to_none=True)
            l=F.cross_entropy(net.logits(x[b],p[b]).flatten(0,2),z[b].flatten())
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score=float(F.cross_entropy(net.logits(x[va],p[va]).flatten(0,2),z[va].flatten()))
            if score<best:
                best=score
                selected=epoch+1
                weights={k:v.clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights)
    x,p,z=x[te],p[te],z[te]
    with torch.no_grad():
        out=net(x,p)
        original=x[:,-1]
        ox=original[:,2]*3.
        oy=original[:,3].abs()
        still=torch.where((ox>2.18)&(oy<.53),0,torch.where((ox<.82)&(oy<.53),2,3))
        def avg(v):
            return v.float().reshape(-1,3).mean(0).tolist()
        log=dict(n=len(x),actions=GOALS,selected=selected,params=sum(v.numel() for v in net.parameters()),
                 accuracy=avg(out.argmax(-1)==z),natural=avg(out[:,0].argmax(-1)==z[:,0]),
                 hold_position=avg(still[:,None]==z[:,0]),classes=[avg(z[:,0]==i) for i in range(4)],
                 recall=[[float((out[:,0,j].argmax(-1)[z[:,0,j]==i]==i).float().mean())
                         if (z[:,0,j]==i).any() else None for j in range(3)] for i in range(4)])
    torch.save(weights,dst/"goal.pt")
    torch.onnx.export(net,(x[:1],p[:1]),str(dst/"goal.onnx"),input_names=["history","forecast"],
                      output_names=["zone"],opset_version=17,dynamo=False)
    ses=ort.InferenceSession(str(dst/"goal.onnx"),providers=["CPUExecutionProvider"])
    ref=np.concatenate([ses.run(None,{"history":a[None],"forecast":b[None]})[0]
                        for a,b in zip(x[:64].cpu().numpy(),p[:64].cpu().numpy())])
    log.update(onnx_error=float(np.max(np.abs(ref-out[:64].cpu().numpy()))),
               sha256=sha256((dst/"goal.onnx").read_bytes()).hexdigest(),
               forecast_model=sha256((OUT/"model"/"opponent.onnx").read_bytes()).hexdigest())
    assert log["onnx_error"]<1.e-4
    (dst/"fit.json").write_text(json.dumps(log,indent=2,allow_nan=False),encoding="utf8")
    print(log)


if __name__=="__main__":
    training()
