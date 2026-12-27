"""GPU training. Action-conditioned prediction of paired instructions, occupancy and future net margin.
Uses shared marginal and alternative conditional distributions. See NeurIPS LIAM and ICML Social Influence.
"""
from pathlib import Path
from copy import deepcopy
import time,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.anticipate294 import OUT,ROOT,OUTPUTS,forecast,predict,read,digest
from strategy_v2.pulse_data import save,directions
from strategy_v2.early294_trial import OUT as DATA,SEED,TRAIN,BOARDS,ARMS,design
SEEDS=(7141,12011,4357)
EPOCHS=22
LOCK=OUT/"plan.json"
def protocol():
    assert read(DATA/"design.json")==design()
    return dict(files={k:digest(ROOT/k) for k in ("anticipate294.py","anticipate294_net.py","pulse_data.py",
       "early294_trial.py","results/early294/design.json")},seeds=list(SEEDS),epochs=EPOCHS,options=list(ARMS[:-1]),
       fit=list(range(SEED,SEED+TRAIN-6)),validation=list(range(SEED+TRAIN-6,SEED+TRAIN)),
       held=list(range(SEED+TRAIN,SEED+BOARDS)),primary="All held complete external positions; 9.6s paired net points vs continue. Keep resets; require no increase in new alert games. Endpoint test separate in shift294.",
       architecture="Three independent GRUs. Shared reference heading and home occupancy at 1.2/3/6, conditional reply for each of 4 policies. Predict the 4 margins and any new warning by 9.6s. Select highest positive min margin with average alarm delta <=0; stale -> continue. No held board tuning.")
class Net(nn.Module):
    def __init__(self,mx,sx,mp,sp):
        super().__init__()
        for k,v in dict(mx=mx,sx=sx,mp=mp,sp=sp).items():self.register_buffer(k,v)
        self.embed=nn.Sequential(nn.Linear(58,48),nn.SiLU())
        self.memory=nn.GRU(48,48,batch_first=True)
        self.scene=nn.Sequential(nn.Linear(48+58+16,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15))
        self.natural=nn.Linear(96,19)
        self.actions=nn.Parameter(torch.randn(1,4,64)*.10)
        self.emb=nn.Linear(96,64)
        self.mind=nn.Sequential(nn.SiLU(),nn.Linear(64,81))
        self.score=nn.Sequential(nn.Linear(64+15+15+12+3,80),nn.SiLU(),nn.Dropout(.12),nn.Linear(80,5))
    def forward(self,x,plan):
        u=((x-self.mx)/self.sx).clamp(-5,5)
        w=((plan-self.mp)/self.sp).clamp(-5,5)
        v=self.memory(self.embed(u))[0][:,-1]
        ctx=self.scene(torch.cat((v,u[:,-1],w),-1))
        ref=self.natural(ctx)
        origin=ref[:,:15].reshape(-1,3,5).softmax(-1)
        original_gate=ref[:,None,15:18].sigmoid()
        bodies=self.emb(ctx)[:,None]+self.actions
        action=self.mind(bodies)
        cond=action[:,:,:75].reshape(-1,4,3,5,5).softmax(-1)
        both=origin[:,None,:,:,None]*cond
        turn=(1.-both.flatten(3)[...,::6].sum(-1)).clamp(0,1)
        enter=action[:,:,75:78].sigmoid()
        leave=action[:,:,78:81].sigmoid()
        gate=torch.stack(((1-original_gate)*(1-enter),(1-original_gate)*enter,original_gate*leave,original_gate*(1-leave)),-1)
        rep=torch.cat((bodies,origin.flatten(1)[:,None].expand(-1,4,-1),both.sum(-2).flatten(2),gate.flatten(2),turn),-1)
        z=self.score(rep)
        alarm=torch.cat((ref[:,18:19],z[:,:,4]),1).sigmoid()
        return origin,both.flatten(3),gate,z[:,:,:4],alarm,turn

class Group(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)
    def forward(self,x,plan):
        return tuple(torch.stack(y,1) for y in zip(*[m(x,plan) for m in self.nets]))

def labels(d):
    y=d["y"][:,:5]
    path=y[:,:,[7,19,39,63]]
    diff=path[...,2]-path[...,3]
    credit=diff[:,1:]-diff[:,:1]
    alarm=(path[:,:,-1,4:7]>d["base"][:,None,4:7]).any(2)
    classes=directions(y[...,9:11])
    pair=5*classes[:,:1]+classes[:,1:]
    p=path[:,:,:3]
    inside=((p[...,0]>=2.08)&(np.abs(p[...,1])<.58)).astype("int64")
    gate=2*inside[:,:1]+inside[:,1:]
    return (classes[:,0],pair,gate,credit.astype("f"),alarm.astype("f"))

def nll(pred,y):return -pred.clamp_min(1.e-7).log().gather(-1,y.unsqueeze(-1)).mean()
def cost(net,x,mem,orig,pair,gate,credit,risk):
    a,b,g,c,w,t=net(x,mem)
    turn=(pair//5!=pair%5).float()
    return (.35*nll(a,orig)+.35*nll(b,pair)+.40*nll(g,gate)+.35*F.binary_cross_entropy(t,turn)
              +.6*F.binary_cross_entropy(w,risk)+.18*F.mse_loss(c,credit))
def source():
    m=read(DATA/"manifest.json")
    assert m["protocol"]==design() and not m["smoke"] and digest(DATA/"data.npz")==m["sha"]
    with np.load(DATA/"data.npz",allow_pickle=False) as f:d=dict(f)
    assert d["replay"].all() and np.array_equal(d["y"][:,0],d["y"][:,-1])
    assert np.array_equal(np.unique(d["board"]),SEED+np.arange(BOARDS))
    return d
def fit():
    assert read(LOCK)==protocol()
    path=OUT/"model.onnx"
    if path.exists():raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.15)
    if not torch.cuda.is_available():raise RuntimeError("GPU required")
    start=time.monotonic()
    data=source()
    take=(data["board"]<SEED+TRAIN)&data["fresh"]&data["valid"].all(1)
    d={k:v[take] for k,v in data.items()}
    rows=[torch.as_tensor(a,device="cuda") for a in (d["x"],d["plan"],*labels(d))]
    is_val=d["board"]>=SEED+TRAIN-6
    tr,val=[torch.as_tensor(np.flatnonzero(m),device="cuda") for m in (~is_val,is_val)]
    stats=[]
    for v in rows[:2]:
        a=v[tr].flatten(0,-2)
        stats.extend([a.mean(0),a.std(0).clamp_min(.02)])
    nets=[];runs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Net(*stats).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        trend=[]
        for e in range(EPOCHS):
            model.train()
            for ix in tr[torch.randperm(len(tr),device="cuda")].split(192):
                opt.zero_grad(set_to_none=True)
                y=cost(model,*(v[ix] for v in rows))
                y.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            model.eval()
            with torch.no_grad():
                score=float(cost(model,*(v[val] for v in rows)))
            if not np.isfinite(score):raise ArithmeticError("invalid validation")
            if not trend or score<min(trend):best=deepcopy(model.state_dict())
            trend.append(score)
        model.load_state_dict(best)
        nets.append(model.eval())
        runs.append(dict(seed=seed,trend=trend,epoch=1+int(np.argmin(trend))))
        print(seed,min(trend),flush=True)
    group=Group(nets).eval()
    with torch.no_grad():
        example=[v[val[:96]] for v in rows[:2]]
        ref={k:v.cpu().numpy() for k,v in zip(("x","plan",*OUTPUTS),(*example,*group(*example)))}
    torch.onnx.export(group.cpu(),tuple(x[:1].cpu() for x in example),str(path),dynamo=False,
        input_names=["x","plan"],output_names=list(OUTPUTS),dynamic_axes={k:{0:"n"} for k in ref},opset_version=17)
    ref_file=OUT/"examples.npz"
    np.savez_compressed(ref_file,**ref)
    info=dict(onnx=digest(path),protocol=digest(LOCK),source=digest(DATA/"manifest.json"),runs=runs,
       count=sum(p.numel() for p in group.parameters()),size=path.stat().st_size,
       gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
       fit=len(tr),validation=len(val),example=digest(ref_file))
    save(OUT/"model.json",info)
    print(info["gpu"],info["fit"],info["validation"],info["seconds"],check_model())
def check_model():
    p=OUT/"examples.npz"
    assert digest(p)==read(OUT/"model.json")["example"]
    with np.load(p) as f:d=dict(f)
    errors=[]
    for n in (1,23,96):
        x=d["x"][:n];u=d["plan"][:n]
        z=forecast(x,u)
        errors.append(max(float(abs(z[k]-d[k][:n]).max()) for k in OUTPUTS))
        blind=x.copy()
        blind[:,-1,6]=0
        assert not predict(blind,u).any()
    assert max(errors)<.0003
    return errors
if __name__=="__main__":
    command=sys.argv[1]
    if command=="lock":
        OUT.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,protocol());print(digest(LOCK))
    elif command=="fit":fit()
    elif command=="check":print(check_model())
    else:raise ValueError(command)
