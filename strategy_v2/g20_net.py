"""Action-dependent pointers to local chess tracks. Auxiliary training labels only.
The set encoder and query attention are shared across all slots. No slot id is an input.
"""
import time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from strategy_v2.g20_live import OUT,STUDY,XKEY,read,put,sha,check,ort
from strategy_v2.g20_fit import arrays,folds,study
OUTPUTS=("value","location","directions","reaction")
class Intent(nn.Module):
    def __init__(self,data,joint):
        super().__init__()
        x=data["x"];self.joint=joint
        self.register_buffer("avg",x.mean((0,1)))
        self.register_buffer("std",x.std((0,1)).clamp(min=.01))
        self.history=nn.Sequential(nn.Linear(30,40),nn.SiLU())
        self.state=nn.GRU(40,48,batch_first=True)
        self.embed=nn.Sequential(nn.Linear(16,40),nn.SiLU(),nn.Linear(40,32),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(48*2+30+5+32+1,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.10))
        self.key=nn.Linear(32,24)
        self.query=nn.Linear(112,7*24)
        self.outside=nn.Linear(112,7*3)
        self.speed=nn.Linear(112,3*2*6)
        self.effect=nn.Linear(112,2*2*4)
        self.project=nn.Sequential(nn.Linear(32+3,12),nn.SiLU())
        self.value=nn.Sequential(nn.Linear(112+7*12+36+16,96),nn.SiLU(),nn.Dropout(.10),nn.Linear(96,24))
    def forward(self,x,early,meta,pieces,valid):
        def norm(x):return ((x-self.avg)/self.std).clamp(-5.,5.)
        def context(x):return self.state(self.history(x))[0][:,-1]
        a=norm(x)
        z=self.embed(pieces)*valid.unsqueeze(-1)
        count=valid.sum(1,keepdim=True)
        pool=z.sum(1)/count.clamp(min=1.)
        f=self.fuse(torch.cat((context(a),context(norm(early)),a[:,-1],meta,pool,count/32.),1))
        # Now, then continue / cap / yield at 0.60 and 1.20 s each.
        attention=torch.bmm(self.query(f).reshape(-1,7,24),self.key(z).transpose(1,2))*(24**-.5)
        attention=attention.masked_fill(valid[:,None,:]<.5,-1.e4)
        p=torch.cat((attention,self.outside(f).reshape(-1,7,3)),2).softmax(-1)
        h=self.speed(f).reshape(-1,3,2,6).softmax(-1)
        y=self.effect(f).reshape(-1,2,2,4).sigmoid()
        attended=self.project(torch.cat((torch.bmm(p[:,:,:32],z),p[:,:,32:]),-1))
        feedback=torch.cat((attended.flatten(1),h.flatten(1),y.flatten(1)),1)
        q=self.value(torch.cat((f,feedback*(1. if self.joint else 0.)),1)).reshape(-1,12,2)
        result=torch.where(meta[:,1:2,None]>.5,q[:,:9],F.pad(q[:,9:],(0,0,0,6)))
        value=torch.cat((torch.zeros_like(result[:,:1]),result[:,1:]),1)
        return value,p,h,y
class Ensemble(nn.Module):
    def __init__(self,m):
        super().__init__();self.members=nn.ModuleList(m)
    def forward(self,x,early,meta,pieces,valid):
        z=[m(x,early,meta,pieces,valid) for m in self.members]
        return tuple(torch.stack([c[j] for c in z],1).mean(1) for j in range(4))
def cost(model,t,idx):
    q,p,h,y=model(*(t[k][idx] for k in XKEY))
    ok=t["mask"][idx]
    val=((q-t["target"][idx]).square().mean(-1)*ok).sum()/ok.sum()
    if model.joint:
        label=t["labels"][idx]
        present=label.sum(-1)>0
        nll=-((p*label).sum(-1).clamp_min(1.e-7).log()*present).sum()/present.sum().clamp(min=1)
        direction=-h.gather(-1,t["heads"][idx].unsqueeze(-1)).clamp_min(1.e-7).log().mean()
        effect=F.binary_cross_entropy(y.clamp(.00001,.99999),t["change"][idx])
        val=val+.03*nll+.018*direction+.06*effect
    return val
def train(method):
    spec=read(STUDY)
    check(spec==study() and method in ("pointer","plain"),"locked study")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.20)
    dev="cuda:0";check(torch.cuda.is_available(),"CUDA")
    d,z=arrays();out={};losses=[];start=time.monotonic()
    for fold,(train,valid) in enumerate(folds(d)):
        idx=np.flatnonzero(z["live"]&train[z["idx"]]);test=np.flatnonzero(valid[z["idx"]])
        ts={k:torch.as_tensor(z[k][idx],device=dev) for k in (*XKEY,"target","heads","change","labels","mask")}
        use={k:torch.as_tensor(z[k][test],device=dev) for k in XKEY}
        nets=[]
        for seed in spec["seeds"]:
            torch.manual_seed(seed)
            m=Intent(ts,method=="pointer").to(dev)
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.005)
            for ep in range(spec["epochs"]):
                for ids in torch.randperm(len(idx),device=dev).split(spec["batch"]):
                    loss=cost(m,ts,ids)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                    opt.step()
            nets.append(m.eval());losses.append(float(loss.detach()))
        net=Ensemble(nets).eval()
        with torch.no_grad():pred=[v.cpu().numpy() for v in net(**use)]
        if fold<4:
            for name,v in zip(OUTPUTS,pred):
                if name=="value" or method=="pointer":
                    out.setdefault(name,np.zeros((len(z["idx"]),*v.shape[1:]),"f"))[test]=v
        print(method,fold,len(idx),len(test),round(time.monotonic()-start,2),flush=True)
    dest=OUT/(method+".onnx")
    if dest.exists():raise FileExistsError(dest)
    argv=tuple(use[k][:1].cpu() for k in XKEY)
    torch.onnx.export(net.cpu(),argv,str(dest),dynamo=False,opset_version=17,input_names=list(XKEY),
          output_names=list(OUTPUTS),dynamic_axes={k:{0:"batch"} for k in (*XKEY,*OUTPUTS)})
    session=ort(method);error=[]
    for n in (1,23,768):
        p=session.run(None,{k:v[:n].cpu().numpy() for k,v in use.items()})
        error.append(max(float(np.abs(a-b[:n]).max()) for a,b in zip(p,pred)))
    check(max(error)<.0003 and np.isfinite(losses).all(),"ONNX export")
    cv=OUT/(method+"_cv.npz")
    with cv.open("xb") as f:np.savez_compressed(f,**out)
    put(OUT/(method+"_fit.json"),dict(study=sha(STUDY),weights={dest.name:sha(dest)},cv=sha(cv),
        losses=losses,error=error,device=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
        parameters=sum(x.numel() for x in net.parameters())))
    print(method,error,flush=True)
if __name__=="__main__":train(sys.argv[1])
