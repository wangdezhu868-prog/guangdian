"""Two-stage paired return network with optional supervised conditional rival transitions."""
import sys,time
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from strategy_v2.g19_live import OUT,TRAIN,read,put,sha,ort,design
from strategy_v2.g19_fit import arrays,folds
class Net(nn.Module):
    def __init__(self,data,mind):
        super().__init__()
        m=data["x"]
        self.register_buffer("mean",m.mean((0,1)))
        self.register_buffer("sd",m.std((0,1)).clamp(min=.01))
        self.mind=mind
        self.embed=nn.Sequential(nn.Linear(30,40),nn.SiLU())
        self.mem=nn.GRU(40,48,batch_first=True)
        self.scene=nn.Sequential(nn.Linear(48*2+30+5,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.12))
        self.original=nn.Linear(96,12)
        self.response=nn.Linear(96,2*2*36)
        self.value=nn.Sequential(nn.Linear(96+36+6,80),nn.SiLU(),nn.Dropout(.10),nn.Linear(80,24))
    def forward(self,x,early,meta):
        def norm(u):return ((u-self.mean)/self.sd).clamp(-5,5)
        a=norm(x)
        now=self.mem(self.embed(a))[0][:,-1]
        old=self.mem(self.embed(norm(early)))[0][:,-1]
        z=self.scene(torch.cat((now,old,a[:,-1],meta),-1))
        origin=self.original(z).reshape(-1,2,6).softmax(-1)
        cond=self.response(z).reshape(-1,2,2,6,6).softmax(-1)
        joint=origin[:,None,:,:,None]*cond
        probabilities=torch.cat((origin[:,None],joint.sum(-2)),1)
        live=joint[:,:,:,:5,:5]
        diag=sum(live[...,i,i] for i in range(5))
        shift=(live.sum((-2,-1))-diag).clamp(0,1)
        shift=torch.cat((torch.zeros_like(shift[:,:1]),shift),1)
        opinion=torch.cat((probabilities.flatten(1),shift.flatten(1)),1)*(1. if self.mind else 0.)
        score=self.value(torch.cat((z,opinion),1)).reshape(-1,12,2)
        first=score[:,:9];late=F.pad(score[:,9:],(0,0,0,6))
        q=torch.where(meta[:,1:2,None]>.5,first,late)
        q=torch.cat((torch.zeros_like(q[:,:1]),q[:,1:]),1)
        return q,probabilities,shift,joint
class Ensemble(nn.Module):
    def __init__(self,nets):
        super().__init__();self.nets=nn.ModuleList(nets)
    def forward(self,x,early,meta):
        values=[m(x,early,meta) for m in self.nets]
        return tuple(torch.stack([v[j] for v in values],1).mean(1) for j in range(3))
def objective(net,items,idx):
    q,p,h,joint=net(*(items[k][idx] for k in ("x","early","meta")))
    y=items["score"][idx];ok=items["mask"][idx]
    loss=((q-y).square().mean(-1)*ok).sum()/ok.sum()
    if net.mind:
        target=items["dir"][idx]
        old=target[:,:1]
        index=old*6+target[:,1:]
        def nll(pred,key):
            return -pred.gather(-1,key[...,None]).clamp_min(1.e-6).log().mean()
        changed=(old!=target[:,1:])&(old!=5)&(target[:,1:]!=5)
        loss=loss+.035*(nll(p[:,:1],old)+nll(joint.flatten(3),index)+
                 F.binary_cross_entropy(h[:,1:].clamp(.00001,.99999),changed.float()))
    return loss
def run(mode):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.14)
    spec=read(TRAIN)
    assert torch.cuda.is_available() and spec==design()
    start=time.monotonic()
    d,table=arrays()
    dev="cuda:0"
    out={};losses=[]
    for fold,(tr,va) in enumerate(folds(d)):
        idx=np.flatnonzero(tr[table["i"]]&table["live"])
        take=np.flatnonzero(va[table["i"]])
        nets=[]
        ts={k:torch.as_tensor(v[idx],device=dev) for k,v in table.items() if k in ("x","early","meta","dir","score","mask")}
        use={k:torch.as_tensor(table[k][take],device=dev) for k in ("x","early","meta")}
        for seed in spec["seeds"]:
            torch.manual_seed(seed)
            net=Net(ts,mode=="joint").to(dev)
            optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
            for e in range(spec["epochs"]):
                for ix in torch.randperm(len(idx),device=dev).split(192):
                    loss=objective(net,ts,ix)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    optimizer.step()
            losses.append(float(loss.detach()))
            nets.append(net.eval())
        net=Ensemble(nets).eval()
        with torch.no_grad():pred=[x.cpu().numpy() for x in net(**use)]
        if fold<4:
            for name,v in zip(("value","direction","change"),pred):
                out.setdefault(name,np.zeros((len(table["i"]),*v.shape[1:]),"f"))[take]=v
        print(mode,fold,len(idx),len(take),round(time.monotonic()-start,2),flush=True)
    dest=OUT/(mode+".onnx")
    if dest.exists():raise FileExistsError(dest)
    argv=tuple(v[:1].cpu() for v in use.values())
    names=["value","direction","change"]
    torch.onnx.export(net.cpu(),argv,str(dest),dynamo=False,opset_version=17,
       input_names=list(use),output_names=names,dynamic_axes={k:{0:"n"} for k in list(use)+names})
    sess=ort(mode)
    errors=[]
    for n in (1,37,len(take)):
        ports=sess.run(None,{k:v[:n].cpu().numpy() for k,v in use.items()})
        errors.append(max(float(np.abs(a-b[:n]).max()) for a,b in zip(ports,pred)))
    assert max(errors)<.0003 and np.isfinite(losses).all()
    f=OUT/(mode+"_cv.npz")
    np.savez_compressed(f,**out)
    put(OUT/(mode+"_fit.json"),dict(study=sha(TRAIN),data=sha(OUT/"paired.json"),weights=sha(dest),
        cv=sha(f),loss=losses,error=errors,params=sum(t.numel() for t in net.parameters()),
        device=torch.cuda.get_device_name(),seconds=time.monotonic()-start))
    print(mode,errors,flush=True)
if __name__=="__main__":run(sys.argv[1])
