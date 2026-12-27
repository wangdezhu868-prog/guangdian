"""Secondary skill forecast training on train-only local frames. This cannot change the route model."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.g7_data import OUT,ROOT,read,save,load,digest,checked,source_hashes,SEEDS,FT
from strategy_v2.g7_intent import forecast
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


class Opponent(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer("mean",x.mean((0,1)))
        self.register_buffer("scale",x.std((0,1)).clamp_min(.05))
        self.rnn=nn.GRU(28,24,batch_first=True)
        self.drop=nn.Dropout(.15)
        self.linear=nn.Linear(24,274)

    def forward(self,x):
        h=self.rnn(((x-self.mean)/self.scale).clamp(-5.,5.))[0][:,-1]
        y=self.linear(self.drop(h))
        return y[:,:238].reshape(-1,17,14),y[:,238:].reshape(-1,12,3)


def train():
    spec=dict(inputs="Three local frames ending at 5.10 s. Active eligible only.",
              labels="Opponent executed skill at 5.10, four 0.30 s steps and three comparison heads. Ended is a separate class.",
              seeds=[77,307,491],epochs=30,hidden=24,main_endpoint="5.70s skill forecast and skill-change among both alive",
              source=source_hashes("train"),base_route=digest(OUT/"fit.json"),
              code={s:digest(ROOT/s) for s in ("g7_intent.py","g7_intent_fit.py","g7_skill_data.py")})
    save(OUT/"intent_plan.json",spec)
    if (OUT/"intent_fit.json").exists():
        raise FileExistsError("Secondary model already frozen")
    from strategy_v2.g7_skill_data import labels
    d=load("train")
    k=d["eligible"]&d["keep"]
    x=torch.tensor(d["frames"][k])
    now,after,change=labels(d,"train")
    a=torch.tensor(np.column_stack([now,after.reshape(len(x),-1)]),dtype=torch.long)
    b=torch.tensor(change.reshape(len(x),-1),dtype=torch.long)
    models=[]
    for seed in spec["seeds"]:
        torch.manual_seed(seed)
        model=Opponent(x)
        opt=torch.optim.AdamW(model.parameters(),lr=.009,weight_decay=.015)
        for epoch in range(spec["epochs"]):
            model.train()
            for ix in torch.randperm(len(x)).split(128):
                opt.zero_grad(set_to_none=True)
                y,z=model(x[ix])
                obj=F.cross_entropy(y.transpose(1,2),a[ix])+.6*F.cross_entropy(z.transpose(1,2),b[ix])
                obj.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
        models.append(model.eval())
    p={key:np.stack([m.state_dict()[key].numpy() for m in models]) for key in models[0].state_dict()}
    with torch.no_grad():
        y,z=zip(*(m(x) for m in models))
        main=torch.stack(y).softmax(-1).mean(0).numpy()
        comp=torch.stack(z).softmax(-1).mean(0).numpy()
    q,w,r=forecast(x.numpy(),p)
    error=max(float(abs(q-main[:,0]).max()),float(abs(w-main[:,1:].reshape(w.shape)).max()),float(abs(r-comp.reshape(r.shape)).max()))
    checked(error<2.e-6,"NumPy export")
    np.savez_compressed(OUT/"intent.npz",**p)
    result=dict(hash=digest(OUT/"intent.npz"),spec=digest(OUT/"intent_plan.json"),
         params=sum(q.numel() for m in models for q in m.parameters()),portable_max_error=error,n=len(x),
         prior=np.eye(14)[a.numpy()].mean(0).tolist(),delta_prior=np.eye(3)[change].mean(0).tolist())
    save(OUT/"intent_fit.json",result)
    print("Frozen",result["hash"],result["params"],error)


if __name__=="__main__":
    train()
