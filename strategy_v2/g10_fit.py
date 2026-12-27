"""CPU-only dense recurrent contact observer. Fitting never loads the evaluation layouts."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
import time
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from strategy_v2.g10_data import OUT,ROOT,load,labels,values,source_hashes,read,save,digest,checked
from strategy_v2.g10_live import predict
from strategy_v2.g10_inputs import TIMES,BENCH,SIZES,BINARY

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
SEEDS=(77,307)
EPOCHS=26
H=48
BATCH=96


class Observer(nn.Module):
    def __init__(self,x,valid):
        super().__init__()
        self.register_buffer("mean",x[valid].mean(0))
        self.register_buffer("scale",x[valid].std(0).clamp_min(.05))
        self.recurrent=nn.GRU(x.size(-1),H,batch_first=True)
        self.head=nn.Linear(H,sum(SIZES))
        self.dropout=nn.Dropout(.12)

    def forward(self,x):
        h=self.recurrent(((x-self.mean)/self.scale).clamp(-5.,5.))[0]
        return self.head(self.dropout(h))

    def export(self):
        r=self.recurrent
        weights=dict(mean=self.mean,scale=self.scale,w_i=r.weight_ih_l0.T,w_h=r.weight_hh_l0.T,
            b_i=r.bias_ih_l0,b_h=r.bias_hh_l0,w_out=self.head.weight.T,b_out=self.head.bias)
        return {k:v.detach().cpu().numpy().copy() for k,v in weights.items()}


def loss(logits,target,active):
    pred=logits[active].split(SIZES,-1)
    ref=target[active].split(SIZES,-1)
    value=2.5*F.binary_cross_entropy_with_logits(pred[0],ref[0])
    for i,w in enumerate([1.,.5,.5],1):
        value=value+w*F.cross_entropy(pred[i],ref[i])
    ok=ref[4]>=0
    if ok.any():
        value=value+.25*F.binary_cross_entropy_with_logits(pred[4][ok],ref[4][ok])
    return value


def train(x,y,active,rows,seeds):
    z=torch.from_numpy(x[rows])
    a=torch.from_numpy(active[rows])
    target=torch.from_numpy(y[rows])
    outputs=[]
    exports=[]
    for seed in seeds:
        torch.manual_seed(seed)
        net=Observer(z,a)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=.015)
        for epoch in range(EPOCHS):
            if epoch==20:
                for g in optimizer.param_groups:
                    g["lr"]=.003
            for ids in torch.randperm(len(z)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                objective=loss(net(z[ids]),target[ids],a[ids])
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                optimizer.step()
        exports.append(net.export())
        net.eval()
        with torch.no_grad():
            q=net(z[:48]).split(SIZES,-1)
            outputs.append(torch.cat([torch.sigmoid(v) if i in (0,4) else v.softmax(-1) for i,v in enumerate(q)],-1).numpy())
    model={k:np.stack([p[k] for p in exports]) for k in exports[0]}
    err=float(np.max(abs(predict(z[:48].numpy(),model)-np.stack(outputs).mean(0))))
    checked(err<1.e-5,"Export drift")
    return model,err


def threshold(y,p):
    options=[]
    for cut in np.arange(.01,.96,.01).round(2):
        hits=p>=cut
        tp=(hits&y).sum()
        options.append((float(2*tp/max(1,y.sum()+hits.sum())),float(cut)))
    return max(options)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/"fit.json").exists():
        raise FileExistsError("Frozen model")
    spec=dict(note="G9 reuse, exploratory before deployment, G9 test outcomes previously known. No new GPU matches.",
        sources=source_hashes("train"),code={k:digest(ROOT/k) for k in ("g10_fit.py","g10_live.py","g10_inputs.py","g10_data.py",
            "g9_data.py","g9_inputs.py","g8_inputs.py")},seeds=list(SEEDS),epochs=EPOCHS,hidden=H,batch=BATCH,
        inputs="PPO only, tick 13 to 40 camera and previous commands with optional delayed bits, no hidden state.",
        split="Board %4==0 to tune global F1 on six reference instants. Refit both modes on all train. No fit or selection on test.",
        primary="Current own contact, slow contact, and progress Brier at t=28 vs visual GRU and frozen G9 forest. Paired cluster bootstrap.",
        additional="Forecast next sample and new rival-side 600ms contact event, rival displacement, command and response. No navigation overrides.",
        transfer="One seed trained on each single physics domain for opposite-domain evaluation only.",
        torch=str(torch.__version__),numpy=np.__version__)
    save(OUT/"plan.json",spec)
    d=load("train")
    active=d["active"]&(np.asarray(TIMES)[None]>=16)
    y=labels(d)
    val=d["board"]%4==0
    checked(set(d["board"][val]).isdisjoint(d["board"][~val]),"Layout leak")
    bench=active&np.isin(TIMES,BENCH)[None]
    rec=dict(plan=digest(OUT/"plan.json"),n=len(y),train_rows=int((~val).sum()),validation_rows=int(val.sum()),
             active=int(active.sum()),models={},calibration={})
    limits={}
    for task in ("validation","full","standard_only","random_only"):
        for mode in ("vision","fused"):
            x=values(d,mode=="fused")
            rows={"validation":~val,"full":np.ones(len(y),bool),"standard_only":d["domain"]==0,"random_only":d["domain"]==1}[task]
            start=time.monotonic()
            model,err=train(x,y,active,rows,SEEDS if task in ("validation","full") else SEEDS[:1])
            stats=dict(n=int(rows.sum()),seconds=round(time.monotonic()-start,3),export_error=err)
            if task=="validation":
                p=predict(x[val],model)
                k=bench[val]
                yv=d["binary"][val]
                cuts=limits[mode]={}
                stats["scores"]={}
                for i,name in enumerate(BINARY[:-1]):
                    f1,cut=threshold(yv[:,:,i][k],p[:,:,i][k])
                    cuts[name]=cut
                    stats["scores"][name]=f1
                rec["calibration"][mode]=stats
            else:
                name=mode if task=="full" else task+"_"+mode
                path=OUT/(name+".npz")
                np.savez_compressed(path,**model)
                stats["sha256"]=digest(path)
                rec["models"][name]=stats
            print(task,mode,stats,flush=True)
    save(OUT/"limits.json",limits)
    rec["limits"]=digest(OUT/"limits.json")
    save(OUT/"fit.json",rec)


if __name__=="__main__":
    main()
