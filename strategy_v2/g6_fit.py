"""Three-thread CPU-only sequence training. No optimizer sees evaluation layouts."""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="3",CUDA_VISIBLE_DEVICES="")
from time import monotonic
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.g6_data import DIMS,OUT,ROOT,HEADS,plan,load,save,read,digest,subset,checked

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
SEEDS=(173,419,794)
H=32
WEIGHTS=(1.,.6,.5,.5,.35,.22)


class Predictor(nn.Module):
    """LIAM-inspired local recurrent encoder with competing outcomes and a paired treatment head."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.embedding=nn.Linear(24,32)
        self.history=nn.GRU(32,H,batch_first=True)
        self.out=nn.Linear(32+H,sum(DIMS))
        self.dropout=nn.Dropout(.15)
        self.register_buffer("clock",torch.eye(4))
        self.register_buffer("mean",torch.zeros(4,20))
        self.register_buffer("scale",torch.ones(4,20))

    def calibrate_input(self,x,valid):
        for i in range(4):
            known=x[valid[:,i],i]
            self.mean[i]=known.mean(0)
            self.scale[i]=known.std(0).clamp_min(.05)

    def forward(self,x):
        z=((x-self.mean)/self.scale).clamp(-5.,5.)
        if self.kind=="motion":
            z=torch.cat([z[:,:,:4],torch.zeros_like(z[:,:,4:])],-1)
        z=torch.cat([z,self.clock.expand(len(z),-1,-1)],-1)
        e=self.embedding(z).tanh()
        if self.kind=="snapshot":
            h,_=self.history(e.flatten(0,1)[:,None])
            h=h.reshape_as(e)
        else:
            h,_=self.history(e)
        return self.out(self.dropout(torch.cat([e,h],-1)))


def loss(logits,labels,val=False):
    total=0.
    for i,(x,w) in enumerate(zip(logits.split(DIMS,-1),WEIGHTS)):
        if val and i>=4:
            continue
        selected=labels[:,:,i]
        mask=selected>=0
        if mask.any():
            total=total+w*F.cross_entropy(x[mask],selected[mask])
    return total


def fit_single(data,val,kind,seed):
    torch.manual_seed(seed)
    net=Predictor(kind)
    x,y=torch.tensor(data["x"]),torch.tensor(data["y"])
    xv,yv=torch.tensor(val["x"]),torch.tensor(val["y"])
    net.calibrate_input(x,torch.tensor(data["live"]))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.015)
    best=float("inf")
    for epoch in range(1,81):
        net.train()
        for idx in torch.randperm(len(x)).split(240):
            optimizer.zero_grad(set_to_none=True)
            obj=loss(net(x[idx]),y[idx])
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            score=loss(net(xv),yv,True).item()
            if score<best:
                best=score
                params={k:v.clone() for k,v in net.state_dict().items()}
                chosen=epoch
            if epoch-chosen>=10:
                break
    net.load_state_dict(params)
    return net,dict(epoch=chosen,best=best)


def probabilities(logits,temperatures):
    return torch.cat([(v/t).softmax(-1).mean(0) for v,t in zip(logits.split(DIMS,dim=-1),temperatures)],-1)


def ensemble(data,val,kind):
    members,logs=zip(*(fit_single(data,val,kind,i) for i in SEEDS))
    with torch.no_grad():
        prediction=torch.stack([net(torch.tensor(val["x"])) for net in members])
        y=torch.tensor(val["y"])
        temps=[]
        for j,z in enumerate(prediction.split(DIMS,-1)[:4]):
            valid=y[:,:,j]>=0
            def objective(t):
                p=(z/t).softmax(-1).mean(0)[valid]
                return F.nll_loss(p.clamp_min(1e-12).log(),y[:,:,j][valid]).item()
            temps.append(min((.70,.80,.90,1.,1.10,1.20,1.35,1.5,1.75,2.),key=objective))
        # Do not calibrate alternative heads on the selectively committed validation arm.
        temps.extend([temps[0],temps[3]])
        artifact={key:np.stack([net.state_dict()[key].numpy() for net in members])
                  for key in members[0].state_dict()}
        artifact["temps"]=np.array(temps)
        artifact["kind"]=np.array(kind)
        def predict(x):
            with torch.no_grad():
                v=torch.stack([net(torch.tensor(x)) for net in members])
                return probabilities(v,temps).numpy()
    return artifact,predict,dict(members=list(logs),temperatures=temps,
                                 params=sum(q.numel() for q in members[0].parameters())*len(members))


def train():
    t0=monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    dst=OUT/"fit.json"
    if dst.exists():
        raise FileExistsError(dst)
    spec=plan()
    spec["code"]={p.name:digest(p) for p in (ROOT/"g6_fit.py",ROOT/"g6_data.py",ROOT/"g5_option.py",
                                     ROOT/"g5_fit.py",ROOT/"g5_report.py",ROOT/"g5_repeat.py")}
    save(OUT/"plan.json",spec)
    data=load("train")
    val=load("val")
    record=dict(training=len(data["x"]),validation=len(val["x"]),seeds=list(SEEDS),
                branch_usable=int((data["y"][:,0,4]>=0).sum()),versions=dict(torch=str(torch.__version__),numpy=np.__version__),
                primary="gru",threads=[torch.get_num_threads(),torch.get_num_interop_threads()],fits={},
                plan=digest(OUT/"plan.json"))
    for name in ("motion","snapshot","gru"):
        state,predict,info=ensemble(data,val,name)
        np.savez_compressed(OUT/(name+".npz"),**state)
        pred=predict(val["x"])
        np.save(OUT/(name+"_val.npy"),pred)
        record["fits"][name]=info
        print(name,info,round(monotonic()-t0,1),flush=True)
    # Leave one distinct 24-layout batch out each time. All opponent and color
    # replicas stay together. Never pick a threshold on cross-fit outcomes.
    oof=np.zeros((*data["live"].shape,sum(DIMS)),np.float32)
    folds=[]
    for block in range(4):
        test=data["block"]==block
        checked(not set(data["board"][test])&set(data["board"][~test]),"OOF leakage")
        state,predict,info=ensemble(subset(data,~test),val,"gru")
        np.savez_compressed(OUT/f"cross_{block}.npz",**state)
        oof[test]=predict(data["x"][test])
        folds.append(info)
        print("fold",block,round(monotonic()-t0,1),flush=True)
    np.save(OUT/"oof.npy",oof)
    record.update(folds=folds,seconds=round(monotonic()-t0,2),
                  hashes={p.name:digest(p) for p in sorted(OUT.glob("*.np*"))})
    save(dst,record)


if __name__=="__main__":
    train()
