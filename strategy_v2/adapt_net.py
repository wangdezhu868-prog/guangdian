"""Predict a rival's next command and action-conditional displacement from a local prefix.

Design references:
  https://raw.githubusercontent.com/uoe-agents/LIAM/main/predator_prey/models.py
  https://proceedings.mlr.press/v48/he16.html
The LSTM has no bidirectional path. All labels are training-only. Absolute
position, velocity, changing board features and commands here are onboard estimates.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.mind_net import cls,labels,load_model
from strategy_v2.gain_net import ROOT,PREV,digest,save
from strategy_v2.feint_arena import RIVALS

OUT=ROOT/"results"/"adapt"
D=12
H=64
MEMBERS=2
# direction 0:5, command change 5, leave 6, return 7, unique leave/return 8/9,
# reverse difference (baseline only) 10/11.
METRICS=("natural","change","leave","return","extra_leave","extra_return","suppressed_leave","suppressed_return")

def dataset(names,device="cuda"):
    rows=[]
    for tag in names:
        src=OUT/tag
        m=json.loads((src/"manifest.json").read_text("utf8"))
        assert m["collector"]==digest(ROOT/"adapt_collect.py") and m["sha_data"]==digest(src/"data.pt")
        assert m["opponents"]==list(RIVALS)
        d=torch.load(src/"data.pt",map_location=device,weights_only=True)
        n,k,_,_=d["history"].shape
        fields={a:d[a].flatten(0,1) for a in ("initial","history","outcome","valid")}
        y,ok=labels(fields)
        y=y.reshape(n,k,7,3,-1)
        changed=y[...,7:8]
        goals=y[...,[12,11]]
        b=goals[:,:,:1]
        label=torch.cat([y[...,:5],changed,goals,goals*(1-b),b*(1-goals)],-1)
        # Targets on the unbranched trajectory are auxiliary only. The dense
        # target window starts at this tick, ends 3s later, same as branch.cls.
        end=2*torch.arange(d["tape"].shape[1],device=device)+20
        cmd=d["commands"]
        last=cmd.shape[1]
        ix=(end[:,None]-6+torch.arange(6,device=device)).clamp(max=last-1)
        dense=cls(cmd[:,ix].mean(2))
        valid=d["good"]&(end<=last)[None,:]&d["good"][:,(end//2-1).clamp_max(d["good"].shape[1]-1)]
        assert (d["role"]==torch.arange(8,device=device).repeat_interleave(2*m["layouts"])).all()
        assert torch.equal(d["history"][:,:,-1],d["tape"][:,d["tick"]//2])
        row=dict(tape=d["tape"],role=d["role"].long(),target=label,board=d["board"],
                 history=d["history"],valid=ok.view(n,k),dense=dense,dense_ok=valid,
                 split=(d["board"]-m["seed"])%8)
        if rows:assert torch.equal(ticks,d["tick"]//2)
        ticks=d["tick"]//2
        rows.append(row)
    return {k:torch.cat([x[k] for x in rows]) for k in rows[0]},ticks


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(32))
        self.register_buffer("scale",torch.ones(32))
        self.embed=nn.Sequential(nn.Linear(32,48),nn.LayerNorm(48),nn.SiLU())
        self.lstm=nn.LSTM(48,H,batch_first=True)
        self.mind=nn.Sequential(nn.Linear(H,48),nn.SiLU())
        self.identity=nn.Linear(48,8)
        self.dense=nn.Linear(48,5)
        self.decode=nn.Sequential(nn.Linear(96,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.12))
        self.shared=nn.Linear(112,3*D)
        self.actions=nn.Linear(112,6*3*D)
    def encode(self,x,state=None):
        e=self.embed(((x-self.mean)/self.scale).clamp(-5.,5.))
        past,new=self.lstm(e,state)
        return e,self.mind(past),new
    def project(self,e,h):
        z=self.decode(torch.cat([e,h],-1))
        a=self.actions(z).reshape(-1,6,3,D)
        return self.shared(z).reshape(-1,1,3,D)+a-a.mean(1,keepdim=True)
    def forward(self,x,ticks):
        e,h,_=self.encode(x)
        head=self.project(e[:,ticks],h[:,ticks]).reshape(x.shape[0],-1,6,3,D)
        return self.identity(h),self.dense(h),head


def probs(raw):
    return torch.cat([raw[...,:5].softmax(-1),raw[...,5:].sigmoid()],-1)


class Committee(nn.Module):
    """Batch size is dynamic in PyTorch. Export is one car, one fresh macro tick."""
    def __init__(self):
        super().__init__()
        self.members=nn.ModuleList([Local() for _ in range(MEMBERS)])
        self.register_buffer("temp",torch.tensor(1.))
        self.register_buffer("mix",torch.ones(4))
    def forward(self,x,h,c,prior):
        ids,ys,hn,cn=[],[],[],[]
        for i,m in enumerate(self.members):
            e,v,(a,b)=m.encode(x[:,None],(h[i:i+1].contiguous(),c[i:i+1].contiguous()))
            ids.append((m.identity(v[:,0])/self.temp).softmax(-1))
            ys.append(probs(m.project(e[:,0],v[:,0])))
            hn.append(a)
            cn.append(b)
        freq=torch.stack(ids).mean(0)
        y=torch.stack(ys).mean(0)
        return freq,self.blend(y,prior),torch.cat(hn),torch.cat(cn)
    def blend(self,y,p):
        old=torch.cat([p[...,:5],p[...,7:8],p[...,12:13],p[...,11:12]],-1)
        w=torch.cat([self.mix[:1].expand(5),self.mix[1:]])
        return torch.cat([old*(1-w)+y[...,:8]*w,y[...,8:]],-1)
    @torch.no_grad()
    def batch(self,x,ticks):
        scores=[m(x,ticks) for m in self.members]
        return torch.stack([s[0] for s in scores]),torch.stack([probs(s[2]) for s in scores]).mean(0)


def loss(model,d,idx,ticks):
    ids,future,p=model(d["tape"][idx],ticks)
    tt=torch.arange(ids.shape[1],device=ids.device)
    mask=d["dense_ok"][idx]&(tt>=8)[None,:]
    types=d["role"][idx,None].expand_as(mask)
    def ce(z,target):
        per=F.cross_entropy(z.transpose(1,2),target,reduction="none")
        return (per*mask).sum()/mask.sum().clamp_min(1)
    ltype=ce(ids,types)
    ldense=ce(future,d["dense"][idx])
    label=d["target"][idx,:,:6]
    # A command cannot differ from itself. Exclude the base self-comparison
    # for all difference labels and keep it for direction and position events.
    directions=-(p[...,:5].log_softmax(-1)*label[...,:5]).sum(-1).mean((2,3))
    aux=F.binary_cross_entropy_with_logits(p[...,5:],label[...,5:],reduction="none")
    brier=aux[:,:,1:,:,0].mean((2,3))
    zones=aux[...,1:3].mean((2,3,4))
    additional=aux[:,:,1:,:,3:].mean((2,3,4))
    ok=d["valid"][idx]
    return .42*ltype+.34*ldense+((directions+1.4*brier+zones+additional)*ok).sum()/ok.sum().clamp_min(1)


def old_prediction(d):
    x=d["history"]
    old=load_model(PREV/"model")
    with torch.no_grad():
        return torch.cat([old(q)[0] for q in x.flatten(0,1).split(512)]).reshape(*x.shape[:2],6,3,13)


@torch.no_grad()
def calibrate(net,d,ticks,idx,prior):
    logits,y=net.batch(d["tape"][idx],ticks)
    labels=d["role"][idx]
    gt=d["target"][idx,:,:6]
    valid=d["valid"][idx]
    # Select one global temperature and one coefficient per event on validation only.
    types=logits[:,:,ticks,:]
    nll=[]
    temps=(.6,.8,1.,1.25,1.5,2.)
    for t in temps:
        q=(types/t).softmax(-1).mean(0)
        nll.append(float(-q.gather(-1,labels[:,None,None].expand(-1,len(ticks),1)).clamp_min(1.e-7).log().mean()))
    net.temp.fill_(temps[nll.index(min(nll))])
    errors=[]
    for w in (0.,.25,.5,.75,1.):
        net.mix.fill_(w)
        diff=(net.blend(y,prior[idx])-gt).square()[valid]
        errors.append(torch.cat([diff[:,0,:,:5].mean().view(1),diff[:,1:,:,5:8].mean((0,1,2))]))
    net.mix.copy_(torch.stack(errors).argmin(0).float()*.25)
    return dict(temp=float(net.temp),mix=net.mix.tolist(),nll=nll,loss=torch.stack(errors).tolist())


def fit(names=("normal","random"),epochs=32,smoke=False):
    torch.manual_seed(9301)
    d,ticks=dataset(names)
    train=(d["split"]<6).nonzero().flatten()
    val=(d["split"]==6).nonzero().flatten()
    if smoke:val=train
    assert train.numel()>0 and val.numel()>0
    assert smoke or not set(d["board"][train].tolist())&set(d["board"][val].tolist())
    dst=OUT/("smoke_model" if smoke else "model")
    dst.mkdir(exist_ok=True,parents=True)
    if (dst/"fit.json").exists() and not smoke:raise FileExistsError(dst)
    net=Committee().cuda()
    logs=[]
    for i,model in enumerate(net.members):
        train_x=d["tape"][train]
        model.mean.copy_(train_x.mean((0,1)))
        model.scale.copy_(train_x.std((0,1)).clamp_min(.075))
        opt=torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.003)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
        best=float("inf")
        record=[]
        for e in range(epochs):
            model.train()
            order=train[torch.randperm(len(train),device="cuda")]
            for idx in order.split(64):
                opt.zero_grad(set_to_none=True)
                cost=loss(model,d,idx,ticks)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            schedule.step()
            model.eval()
            with torch.no_grad():
                measure=float(loss(model,d,val,ticks))
            record.append(measure)
            if measure<best:
                best=measure
                choose=e+1
                weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            if (e+1)%8==0:print(i+1,e+1,round(measure,4),flush=True)
        model.load_state_dict(weights)
        logs.append(dict(selected_epoch=choose,val=record))
    net.eval()
    prior=old_prediction(d)
    cal=calibrate(net,d,ticks,val,prior)
    torch.save(net.state_dict(),dst/"net.pt")
    # Export one step only. The caller owns the two LSTM states.
    import numpy as np
    import onnxruntime as ort
    model=net.cpu()
    state=torch.zeros((MEMBERS,1,H))
    batch=(torch.zeros((1,32)),state,state.clone(),torch.zeros(1,6,3,13))
    names_in=["frame","h","c","prior"]
    torch.onnx.export(model,batch,dst/"adapt.onnx",opset_version=17,input_names=names_in,
                      output_names=["style","reply","hn","cn"],dynamo=False)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(dst/"adapt.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    x=d["tape"][val[0]].cpu()
    ref=prior[val[0]].cpu()
    gap=0.
    h,c=state,state.clone()
    nh,nc=h.numpy(),c.numpy()
    with torch.no_grad():
        for j,frame in enumerate(x):
            p=ref[(j%len(ref))][None]
            style,reply,h,c=model(frame[None],h,c,p)
            got=session.run(None,dict(zip(names_in,[frame[None].numpy(),nh,nc,p.numpy()])))
            nh,nc=got[2:]
            gap=max(gap,max(float(np.max(np.abs(a-b.numpy()))) for a,b in zip(got,(style,reply,h,c))))
    assert gap<.002,gap
    info=dict(calibration=cal,seed=9301,logs=logs,params=sum(a.numel() for a in net.parameters()),
              train=len(train),val=len(val),steps=len(x),timesteps=ticks.tolist(),device=torch.cuda.get_device_name(),
              roles=RIVALS,inputs={k:digest(OUT/k/"data.pt") for k in names},onnx_error=gap,
              weights=digest(dst/"net.pt"),onnx=digest(dst/"adapt.onnx"),code=digest(Path(__file__)))
    save(dst/"fit.json",info)
    print("params",info["params"],"error",gap,"validation calibration",cal["temp"],cal["mix"])


def load(device="cuda",dst=OUT/"model"):
    spec=json.loads((dst/"fit.json").read_text("utf8"))
    assert spec["weights"]==digest(dst/"net.pt")
    net=Committee().to(device)
    net.load_state_dict(torch.load(dst/"net.pt",weights_only=True,map_location=device))
    return net.eval()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    if cli.parse_args().smoke:fit(("smoke",),2,True)
    else:fit()
