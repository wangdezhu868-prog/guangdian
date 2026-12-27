"""Post-hoc auxiliary challenge. Reuses G7 LIAM-inspired hidden size, seeds and optimization."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.g8_data import OUT,ROOT,load,source_hashes,read,save,digest,checked
from strategy_v2.g8_gru import forecast
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


class Auxiliary(nn.Module):
    def __init__(self,x,kind):
        super().__init__()
        self.register_buffer("mean",x.mean(0))
        self.register_buffer("scale",x.std(0).clamp_min(.05))
        self.rnn=nn.GRU(40,24,batch_first=True)
        self.head=nn.Linear(36,112)
        self.dropout=nn.Dropout(.15)
        self.kind=kind

    def forward(self,x):
        z=((x-self.mean)/self.scale).clamp(-5.,5.)
        f=z[:,:120].reshape(-1,3,40)
        h=self.rnn(f if self.kind=="gru" else f[:,2:])[0][:,-1]
        y=self.head(self.dropout(torch.cat((h,z[:,120:]),1)))
        return [a.reshape(len(x),*s) for a,s in zip(y.split([64,12,4,4,28],-1),
                  [(2,4,8),(4,3),(4,),(2,2),(2,14)])]


def targets(d,k):
    cmd=d["cmd"][k][:,[0,2]]
    changed=d["response"][k,1]
    reward=(d["win"][k,0]+2*d["win"][k,2]).astype(int)
    touched=d["labels"][k,0,0,:2]
    sk=d["skill"][k][:,[0,2],1]
    skill=np.where(cmd[:,:,1]>=5,13,np.where(sk<0,12,sk))
    return [torch.tensor(y,dtype=torch.long) for y in (cmd,changed,reward,touched,skill)]


def train():
    spec=dict(status="Retrospective after aggregate G8 results. No release or change to frozen policy.",
        scope="Train layouts only, no test-based early stopping. Single snapshot vs recurrent; 3.60s rival command change.",
        seeds=[77,307,491],epochs=30,hidden=24,weights=[1.,.6,.6,.3,.3],
        training=source_hashes("train"),main_results=digest(OUT/"report.json"),confirmation=digest(OUT/"confirm"/"report.json"),
        code={s:digest(ROOT/s) for s in ("g8_gru.py","g8_gru_fit.py","g8_inputs.py","g8_data.py")})
    save(OUT/"gru_plan.json",spec)
    if (OUT/"gru_fit.json").exists():
        raise FileExistsError("Auxiliary locked")
    d=load("train")
    k=d["mask"][:,0]
    x=torch.tensor(d["x"][k])
    y=targets(d,k)
    rec=dict(plan=digest(OUT/"gru_plan.json"),n=len(x))
    for kind in ("snapshot","gru"):
        models=[]
        for seed in spec["seeds"]:
            torch.manual_seed(seed)
            net=Auxiliary(x,kind)
            optim=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=.015)
            for _ in range(spec["epochs"]):
                for ix in torch.randperm(len(x)).split(128):
                    optim.zero_grad(set_to_none=True)
                    pred=net(x[ix])
                    loss=sum(w*F.cross_entropy(q.reshape(-1,q.shape[-1]),z[ix].reshape(-1))
                             for w,q,z in zip(spec["weights"],pred,y))
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    optim.step()
            models.append(net.eval())
        p={key:np.stack([m.state_dict()[key].numpy() for m in models]) for key in models[0].state_dict()}
        p["kind"]=np.array(kind)
        with torch.no_grad():
            baseline=[torch.stack(t).softmax(-1).mean(0).numpy() for t in zip(*(m(x) for m in models))]
        out=forecast(d["frames"][k,:3],d["state"][k],p)
        error=max(float(abs(a-b).max()) for a,b in zip(out,baseline))
        checked(error<2.e-6,"GRU export")
        path=OUT/(kind+".npz")
        np.savez_compressed(path,**p)
        rec[kind]=dict(hash=digest(path),parameters=sum(z.numel() for m in models for z in m.parameters()),error=error)
        print(kind,rec[kind])
    save(OUT/"gru_fit.json",rec)


if __name__=="__main__":
    train()
