"""Counterfactual direction and displacement forecasts. Trained on old matched forks only.
Related ideas: LIAM (local recurrent inputs), ICML 2017 TARNet, ICML 2019 Jaques et al.,
Set Transformer attention pooling. The explicit 2x2 event split is a task-specific ablation.
"""
import sys,time,copy
import torch
from torch import nn
from torch.nn import functional as fn
import numpy as np
from strategy_v2.whole294_data import F,ROOT,OUT,digest,read,save
from strategy_v2.lanes_live import session
SEEDS=[2911,4777]
IN=["x","p","h"]
KEYS=["original","joint","shift","event","distance","gain","direct","warning"]
NAMES=IN+["pair","dist","outcome","danger"]
EPOCHS=18
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs=nn.Sequential(nn.Linear(66,48),nn.SiLU())
        self.g=nn.GRU(48,64,batch_first=True)
        self.set=nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,32))
        self.query=nn.Linear(64,64)
        self.scene=nn.Sequential(nn.Linear(64+48+32*3+17,144),nn.SiLU(),nn.Dropout(.12))
        self.origin=nn.Linear(144,15)
        self.transfer=nn.Sequential(nn.Linear(144,96),nn.SiLU(),nn.Linear(96,150))
        self.motion=nn.Linear(144,6)
        self.score=nn.Sequential(nn.Linear(144,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,53))
    def forward(self,x,p,h):
        frames=self.obs(x)
        hist=self.g(frames)[0][:,-1]
        piece_features=self.set(p)
        ok=p[:,:,13:14]
        # Two history-conditioned queries over the visible set. Empty frames map to zero.
        weights=(self.query(hist).reshape(-1,2,32)@piece_features.transpose(1,2))*.1767767
        alpha=(weights+(ok.transpose(1,2)-1.)*10000.).softmax(-1)
        fused=(alpha@(ok*piece_features)).flatten(1)
        summary=self.scene(torch.cat((hist,frames[:,-1],fused,(ok*piece_features).sum(1)/6.,h),1))
        base=self.origin(summary).reshape(-1,3,5).softmax(-1)
        cond=self.transfer(summary).reshape(-1,2,3,5,5).softmax(-1)
        joint=(base[:,None,:,:,None]*cond).flatten(-2)
        turn=(1.-joint[:,:,:,::6].sum(-1)).clamp(0.,1.)
        motion=self.motion(summary).reshape(-1,2,3)
        far=motion[:,:,:2].sigmoid()
        dist=fn.softplus(motion[:,:,2])
        prob=torch.stack((1.-turn[:,:,1],turn[:,:,1]),-1)
        event=(prob[...,None]*torch.stack((1.-far,far),-1)).flatten(2)
        raw=self.score(summary)
        val=raw[:,:40].reshape(-1,2,4,5).softmax(-1)
        direct=raw[:,40:50].reshape(-1,2,5).softmax(-1)
        warn=raw[:,50:].sigmoid()
        gain=(val*event[:,:,:,None]).sum(2)
        return base,joint,turn,event,dist,gain,direct,warn,val

def loss(net,x,p,h,pair,distance,returns,warning):
    base,joint,turn,event,dist,gain,direct,warn,val=net(x,p,h)
    def ce(y,t):
        return -y.clamp_min(1.e-7).log().gather(-1,t.long().unsqueeze(-1)).mean()
    change=(pair[:,1:]//5!=pair[:,1:]%5)
    idx=2*change[:,:,1].long()+(distance>=150).long()
    selected=val.gather(2,idx[...,None,None].expand(-1,-1,1,5)).squeeze(2)
    # The observed event supervises its leaf in training only. Inference always marginalizes.
    return (.70*ce(base,pair[:,0]%5)+.62*ce(joint,pair[:,1:])+.42*ce(event,idx)
           +.30*fn.binary_cross_entropy(turn,change.float())+.45*fn.smooth_l1_loss(dist,distance*.001,beta=.12)
           +.9*ce(selected,returns)+.75*ce(gain,returns)+ce(direct,returns)
           +.4*fn.binary_cross_entropy(warn,warning))

class Mean(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)
    def forward(self,x,p,h):
        outputs=[net(x,p,h)[:-1] for net in self.nets]
        return tuple(torch.stack(v).mean(0) for v in zip(*outputs))
def train():
    t=time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if (F/"forecast.json").exists():raise FileExistsError(F)
    origin=read(F/"archive.json")
    assert origin["code"]==digest(ROOT/"whole294_data.py") and origin["sha"]==digest(F/"learn.npz")
    with np.load(F/"learn.npz",allow_pickle=False) as f:
        ids=f["board"]
        data=[torch.as_tensor(f[k],device="cuda") for k in NAMES]
    train,val=[torch.as_tensor(np.flatnonzero(q),device="cuda") for q in (ids%5!=0,ids%5==0)]
    nets=[];history=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Actor().cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.012)
        curve=[]
        for ep in range(EPOCHS):
            model.train()
            for ix in train[torch.randperm(len(train),device="cuda")].split(512):
                optimizer.zero_grad(set_to_none=True)
                q=loss(model,*[d[ix] for d in data])
                q.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                s=sum(float(loss(model,*[d[i] for d in data]))*len(i) for i in val.split(512))/len(val)
            assert np.isfinite(s)
            if not curve or s<min(curve):best=copy.deepcopy(model.state_dict())
            curve.append(s)
            if ep%6==5:print(seed,ep+1,s,round(time.monotonic()-t,2),flush=True)
        model.load_state_dict(best)
        nets.append(model.eval())
        history.append(dict(seed=seed,validation=curve,epoch=1+int(np.argmin(curve))))
    group=Mean(nets).eval()
    torch.save(group.state_dict(),F/"forecast.pt")
    with torch.no_grad():
        ix=val[::max(1,len(val)//64)][:64]
        x=tuple(q[ix] for q in data[:3])
        ref={k:a.cpu().numpy() for k,a in zip(IN+KEYS,(*x,*group(*x)))}
    dst=F/"forecast.onnx"
    torch.onnx.export(group.cpu(),tuple(a[:1].cpu() for a in x),str(dst),opset_version=17,dynamo=False,
        input_names=IN,output_names=KEYS,dynamic_axes={k:{0:"n"} for k in IN+KEYS})
    cpu=session(F,dst.name,{"onnx":digest(dst)},"onnx")
    errors=[]
    for n in (1,64):
        for order in (slice(None),slice(None,None,-1)):
            inputs={k:v[:n].copy() for k,v in ref.items() if k in IN}
            inputs["p"]=inputs["p"][:,order].copy()
            ans=cpu.run(KEYS,inputs)
            errors.append(max(float(abs(v-ref[k][:n]).max()) for k,v in zip(KEYS,ans)))
    assert max(errors)<.0005,errors
    np.savez_compressed(F/"example.npz",**ref)
    report=dict(archive=digest(F/"archive.json"),source=digest(ROOT/"whole294_net.py"),runs=history,validation="boards mod 5 == 0",
        examples=digest(F/"example.npz"),onnx=digest(dst),weights=digest(F/"forecast.pt"),
        train=len(train),val=len(val),boards=np.unique(ids).tolist(),device=torch.cuda.get_device_name(),
        seconds=time.monotonic()-t,params=sum(v.numel() for v in group.parameters()),errors=errors)
    save(F/"forecast.json",report)
    print(report["train"],report["val"],report["seconds"],report["params"],errors)
if __name__=="__main__":train()
