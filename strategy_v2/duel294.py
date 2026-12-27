"""Exploratory paired-action heads on the same observed early archive, no new confirmatory claim.
Dueling value/advantage decomposition: Wang et al., ICML 2016; TorchRL Dueling*DQNet.
This predicts future measurements under each option, not Bellman targets.
"""
from pathlib import Path
import time,copy,sys
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from strategy_v2.anticipate294_net import (ROOT,SEEDS,SEED,TRAIN,EPOCHS,labels,nll,Group,OUTPUTS,
               DATA,source,save,read,digest)
from strategy_v2.anticipate294 import choose,check
from strategy_v2.anticipate294_review import paired
from strategy_v2.lanes_live import session
from strategy_v2.watch_metric import auc
OUT=ROOT/"results/duel294"
def protocol():
    return dict(code=digest(Path(__file__)),data=digest(DATA/"data.npz"),
        base=digest(ROOT/"results/anticipate294/plan.json"),seeds=list(SEEDS),epochs=EPOCHS,
        train=34,val=6,hold=24,variants=["dueling","blind"],
        objective="Exploratory. Original holdout already reviewed. Compare same training cutoff, dates, scores, alert gate, horizons and ensemble seeds. Independent per-option output weights; no encouragement or penalty based on action frequency. Blind omits auxiliary opponent heads and their gradients in value estimation.")
class Net(nn.Module):
    def __init__(self,stats,blind):
        super().__init__()
        self.blind=blind
        for k,v in zip(("mx","sx","mp","sp"),stats):self.register_buffer(k,v)
        self.embed=nn.Sequential(nn.Linear(58,48),nn.SiLU())
        self.memory=nn.GRU(48,48,batch_first=True)
        self.scene=nn.Sequential(nn.Linear(48+58+16,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15))
        self.hyp=nn.Linear(96,18)
        self.other=nn.Linear(96,4*81)
        self.pred=nn.Sequential(nn.Linear(96+4*(3+12+15)+15,128),nn.SiLU(),nn.Dropout(.12))
        self.common=nn.Linear(128,4)
        self.rel=nn.Linear(128,16)
        self.alarms=nn.Linear(128,5)
    def forward(self,x,plan):
        u=((x-self.mx)/self.sx).clamp(-5,5)
        w=((plan-self.mp)/self.sp).clamp(-5,5)
        z=self.scene(torch.cat((self.memory(self.embed(u))[0][:,-1],u[:,-1],w),-1))
        pre=self.hyp(z)
        act=self.other(z).reshape(-1,4,81)
        origin=pre[:,:15].reshape(-1,3,5).softmax(-1)
        p=pre[:,None,15:].sigmoid()
        enter,leave=act[:,:,75:78].sigmoid(),act[:,:,78:81].sigmoid()
        joint=torch.stack(((1-p)*(1-enter),(1-p)*enter,p*leave,p*(1-leave)),-1)
        pair=origin[:,None,:,:,None]*act[:,:,:75].reshape(-1,4,3,5,5).softmax(-1)
        turn=(1.-pair.flatten(3)[...,::6].sum(-1)).clamp(0,1)
        response=torch.cat((origin.flatten(1),turn.flatten(1),joint.flatten(1),pair.sum(-2).flatten(1)),1)
        hidden=self.pred(torch.cat((z,response*(0. if self.blind else 1.)),1))
        advantage=self.rel(hidden).reshape(-1,4,4)
        values=self.common(hidden)[:,None]+advantage-advantage.mean(1,keepdim=True)
        return origin,pair.flatten(3),joint,values,self.alarms(hidden).sigmoid(),turn

def loss(net,x,m,orig,pair,g,credit,risk):
    a,b,c,d,e,f=net(x,m)
    aux=.35*nll(a,orig)+.35*nll(b,pair)+.40*nll(c,g)+.35*F.binary_cross_entropy(f,(pair//5!=pair%5).float())
    return (.0 if net.blind else 1.)*aux+.18*F.mse_loss(d,credit)+.6*F.binary_cross_entropy(e,risk)
def train(mode):
    assert read(OUT/"design.json")==protocol()
    path=OUT/(mode+".onnx")
    if path.exists():raise FileExistsError(path)
    data=source()
    valid=data["valid"].all(1)
    take=(data["board"]<SEED+TRAIN)&valid&data["fresh"]
    held=(data["board"]>=SEED+TRAIN)&valid&(data["role"]<8)
    d={k:v[take] for k,v in data.items()}
    rows=[torch.as_tensor(a,device="cuda") for a in (d["x"],d["plan"],*labels(d))]
    is_val=d["board"]>=SEED+TRAIN-6
    tr,val=[torch.as_tensor(np.flatnonzero(m),device="cuda") for m in (~is_val,is_val)]
    stats=[]
    for v in rows[:2]:
        a=v[tr].flatten(0,-2)
        stats.extend([a.mean(0),a.std(0).clamp_min(.02)])
    nets=[];runs=[];start=time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Net(stats,mode=="blind").cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
        trace=[]
        for epoch in range(EPOCHS):
            net.train()
            for ix in tr[torch.randperm(len(tr),device="cuda")].split(192):
                opt.zero_grad(set_to_none=True)
                cost=loss(net,*(v[ix] for v in rows))
                cost.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            with torch.no_grad():score=float(loss(net,*(v[val] for v in rows)))
            if not trace or score<min(trace):weights=copy.deepcopy(net.state_dict())
            trace.append(score)
        net.load_state_dict(weights)
        nets.append(net.eval())
        runs.append(dict(seed=seed,best=int(np.argmin(trace))+1,trace=trace))
    group=Group(nets).eval()
    with torch.no_grad():
        obs=[a[val[:96]] for a in rows[:2]]
        ref={k:v.cpu().numpy() for k,v in zip(OUTPUTS,group(*obs))}
    torch.onnx.export(group.cpu(),tuple(x[:1].cpu() for x in obs),str(path),dynamo=False,
        input_names=["x","plan"],output_names=list(OUTPUTS),dynamic_axes={k:{0:"n"} for k in ("x","plan",*OUTPUTS)},opset_version=17)
    meta=dict(onnx=digest(path),runs=runs,protocol=digest(OUT/"design.json"),
        seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),params=sum(v.numel() for v in group.parameters()))
    s=session(OUT,path.name,meta,"onnx")
    def run(x,m):
        z=dict(zip(OUTPUTS,s.run(list(OUTPUTS),dict(x=x,plan=m))))
        check(z)
        return z
    test=run(*(v.cpu().numpy() for v in obs))
    err=max(float(np.max(abs(test[k]-v))) for k,v in ref.items())
    assert err<.0003
    dd={k:v[held] for k,v in data.items()}
    pred=run(dd["x"],dd["plan"])
    outcomes=labels(dd)
    actions=choose(pred,dd["fresh"])
    alt=np.column_stack((np.zeros(len(actions)),pred["credit"][:,:,:,-1].mean(1))).argmax(1)
    alt=np.where(dd["fresh"],alt,0)
    scores=np.column_stack((np.zeros(len(actions)),outcomes[-2][:,:,-1]))
    risk=outcomes[-1]
    def assess(selection):
        ix=np.arange(len(selection))
        delta=scores[ix,selection]
        return dict(n=len(selection),choice=np.bincount(selection,minlength=5).tolist(),mean=float(delta.mean()),
            ci=paired(dd["board"],delta),alerts=int(risk[ix,selection].sum()),original=int(risk[:,0].sum()))
    meta.update(max_error=err,primary=assess(actions),unrestricted=assess(alt))
    if mode=="dueling":
        ref=outcomes[1];turn=ref//5!=ref%5
        meta["turn_auc"]=[auc(pred["change"].mean(1)[:,:,i],turn[:,:,i]) for i in range(3)]
    np.savez_compressed(OUT/(mode+"_hold.npz"),board=dd["board"],actions=actions,unrestricted=alt,credit=pred["credit"],risk=pred["warning"],scores=scores,alerts=risk)
    save(OUT/(mode+".json"),meta)
    print(mode,meta["primary"],meta["unrestricted"],flush=True)
if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=="lock":
        if (OUT/"design.json").exists():raise FileExistsError("locked")
        save(OUT/"design.json",protocol())
    elif sys.argv[1]=="train":
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.12)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        for mode in ("dueling","blind"):train(mode)
