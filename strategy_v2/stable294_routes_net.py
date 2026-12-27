"""Causal recurrent CoverNet variant. Forecast observed future positions, not hidden intentions."""
import sys,time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from strategy_v2.stable294_routes_data import FOLDER,ROOT,OUT,supervised,target,digest,read,save
from strategy_v2.lanes_live import session
LOCK=FOLDER/"plan.json"
def plan():
    r=read(FOLDER/"training.json")
    assert r["source"]==digest(ROOT/"stable294_routes_data.py") and r["data"]==digest(FOLDER/"training.npz")
    return dict(input=digest(FOLDER/"training.json"),files={k:digest(ROOT/(k+".py")) for k in
        ("stable294_routes_data","stable294_routes_net","stable294_routes","stable294_routes_eval")},
        study="Descriptive only. Local rival positions at 1.2,3,6s. Test on fixed and noise from 0 to 96s, grouped by board. No sample of either archived test tape used to fit or choose models. CoverNet nearest center categorical loss, auxiliary zone heads. Compare holding position and constant velocity.",
        seed=94017,epochs=12,groups=64)
class Net(nn.Module):
    def __init__(self,centers):
        super().__init__()
        self.register_buffer("centers",torch.as_tensor(centers.reshape(64,6)))
        self.embed=nn.Sequential(nn.Linear(58,64),nn.SiLU())
        self.rnn=nn.GRU(64,80,batch_first=True)
        self.head=nn.Sequential(nn.Linear(80+8,96),nn.SiLU(),nn.Linear(96,70))
    def forward(self,x,state):
        v,h=self.rnn(self.embed(x),state)
        z=self.head(torch.cat((v,x[:,:,:8]),-1))
        p=z[:,:,:64].softmax(-1)
        delta=(p@self.centers).reshape(x.shape[0],x.shape[1],3,2)
        zones=z[:,:,64:].sigmoid().reshape(x.shape[0],x.shape[1],3,2)
        return p,delta,zones,h
def objective(net,x,y,z,q):
    prob,delta,zone,_=net(x,x.new_zeros((1,len(x),80)))
    ok=(y!=255).float()
    den=ok.sum().clamp_min(1.)
    c=F.nll_loss(prob.clamp_min(1.e-8).log().transpose(1,2),y,reduction="none",ignore_index=255)
    d=F.smooth_l1_loss(delta,z,reduction="none",beta=.12).mean((2,3))
    a=F.binary_cross_entropy(zone,q,reduction="none").mean((2,3))
    return ((c+2.*d+a)*ok).sum()/den
def run():
    spec=plan();assert read(LOCK)==spec
    dest=FOLDER/"route.onnx"
    if dest.exists():raise FileExistsError(dest)
    if not torch.cuda.is_available():raise RuntimeError("GPU required")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(spec["seed"])
    with np.load(FOLDER/"training.npz") as h:
        board,x,y,centers=[h[k] for k in ("board","x","label","centers")]
    old,fut,ok=target(x)
    assert np.array_equal(ok,y!=255)
    a,b=fut[...,0],abs(fut[...,1])
    zones=np.stack(((a>=2.08)&(b<.58),(a<.92)&(b<.54)),-1)
    dev="cuda"
    values=[torch.from_numpy(u) for u in (supervised(x),y.astype("int64"),fut-old[:,:,None],zones.astype("f"))]
    train=torch.from_numpy(np.flatnonzero(board%5!=0));val=torch.from_numpy(np.flatnonzero(board%5==0))
    net=Net(centers).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    losses=[];t0=time.perf_counter()
    print(torch.cuda.get_device_name(),len(train),len(val),flush=True)
    def loss(ids):return objective(net,*(u[ids].to(dev) for u in values))
    for ep in range(spec["epochs"]):
        net.train()
        if ep in (7,10):opt.param_groups[0]["lr"]*=.4
        for ix in train[torch.randperm(len(train))].split(96):
            opt.zero_grad(set_to_none=True)
            loss(ix).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
        net.eval()
        with torch.no_grad():v=float(sum(len(ix)*loss(ix) for ix in val.split(128))/len(val))
        if not np.isfinite(v):raise ValueError("loss")
        if not losses or v<min(losses):best=deepcopy(net.state_dict())
        losses.append(v)
        print(ep+1,round(v,6),round(time.perf_counter()-t0,2),torch.cuda.max_memory_allocated(),flush=True)
    net.load_state_dict(best)
    seconds=time.perf_counter()-t0
    obs=values[0][val[:12]].to(dev)
    h=obs.new_zeros((1,len(obs),80))
    with torch.no_grad():expected=[a.cpu().numpy() for a in net(obs,h)]
    inputs=["x","state"];outputs=["prob","delta","zone","memory"]
    axes={k:{0:"batch",1:"time"} for k in ["x","prob","delta","zone"]}
    axes.update({k:{1:"batch"} for k in ["state","memory"]})
    torch.onnx.export(net.cpu(),(obs[:1,:1].cpu(),h[:,:1].cpu()),str(dest),dynamo=False,opset_version=17,
       input_names=inputs,output_names=outputs,dynamic_axes=axes)
    ort=session(FOLDER,dest.name,{"onnx":digest(dest)},"onnx")
    args=dict(x=obs.cpu().numpy(),state=h.cpu().numpy())
    actual=ort.run(None,args)
    err=max(float(abs(g-v).max()) for g,v in zip(expected,actual))
    assert err<5.e-4
    path=FOLDER/"sample.npz"
    np.savez_compressed(path,x=args["x"],**dict(zip(outputs,expected)))
    dictionary=FOLDER/"centers.npy";np.save(dictionary,centers)
    data=dict(plan=digest(LOCK),onnx=digest(dest),centers=digest(dictionary),sample=digest(path),
          params=sum(p.numel() for p in net.parameters()),bytes=dest.stat().st_size,
          best=int(np.argmin(losses)+1),loss=losses,seconds=seconds,gpu=torch.cuda.get_device_name(),
          error=err,peak=torch.cuda.max_memory_allocated())
    save(FOLDER/"net.json",data)
    print(data)
if __name__=="__main__":
    if sys.argv[1]=="lock":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan())
    elif sys.argv[1]=="fit":run()
    else:raise ValueError("lock or fit")
