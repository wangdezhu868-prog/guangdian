"""RTDL-like tabular residual blocks and a shared paired-outcome head. Labels = same physics, alternative choice.
See https://github.com/yandex-research/rtdl-revisiting-models and https://github.com/uoe-agents/LIAM .
The late-match tree is enumerated offline, with no logged-action propensity estimation.
"""
import copy,sys,time
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from strategy_v2.fuse294_fields import FOLDER,NAMES,TARGETS,ROOT,PRIOR,read,save,digest
INPUTS=("local","arm","base","extra")
OUTPUTS=("reward","warning","turn","gate")
SEEDS=(62731,14083,95519)
EPOCHS=13
LOCK=FOLDER/"plan.json"
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.ReLU(),nn.Dropout(.18),nn.Linear(128,d))
    def forward(self,x):return x+self.f(x)

def inverse(p):
    v=p.clamp(1.e-5,1.-1.e-5)
    return torch.log(v)-torch.log(1.-v)

class Critic(nn.Module):
    def __init__(self,stats,mode):
        super().__init__()
        for k,v in stats.items():self.register_buffer(k,v)
        self.use_extra=float(mode=="fused")
        self.context=nn.Linear(len(stats["mu"])+len(stats["xm"]),80)
        self.arm=nn.Linear(len(stats["am"]),80,bias=False)
        self.tower=nn.Sequential(Block(80),Block(80),nn.LayerNorm(80),nn.ReLU())
        self.event=nn.Linear(80,12)
        self.tail=nn.Sequential(nn.Linear(80+15,64),nn.SiLU(),nn.Dropout(.10),nn.Linear(64,6))
        self.register_buffer("modify",torch.tensor([0.,1.,1.]).reshape(1,3,1))
    def forward(self,local,arm,base,extra):
        x=((local-self.mu)/self.sd).clamp(-5.,5.)
        u=((extra-self.xm)/self.xs).clamp(-5.,5.)*self.use_extra
        a=((arm-self.am)/self.astd).clamp(-5.,5.)
        ctx=self.context(torch.cat((x,u),-1))
        body=self.tower(ctx[:,None,None,:]+self.arm(a))
        # The second action starts AFTER all three route horizons of the current choice.
        # No later command is used for predicting either response or physical occupancy.
        z=self.event(body[:,:,0]).reshape(-1,3,3,4)
        turn=(inverse(arm[:,:,0,21:24])+z[:,:,:,0]).sigmoid()*self.modify
        natural=z[:,:1,:,1].sigmoid()
        enter=z[:,:,:,2].sigmoid()*self.modify
        leave=z[:,:,:,3].sigmoid()*self.modify
        joint=torch.stack(((1-natural)*(1-enter),(1-natural)*enter,natural*leave,natural*(1-leave)),-1)
        reaction=torch.cat((turn,joint.flatten(2)),2)[:,:,None,:].expand(-1,-1,3,-1)
        r=self.tail(torch.cat((body,reaction),3))
        reward=(base[:,:,:,:5].clamp_min(1.e-6).log()+r[:,:,:,:5]).softmax(-1)
        alarm=(inverse(base[:,:,:,5])+r[:,:,:,5]).sigmoid()
        return reward,alarm,turn,joint

class Bag(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)
    def forward(self,local,arm,base,extra):
        return tuple(torch.stack(y,1) for y in zip(*[net(local,arm,base,extra) for net in self.nets]))

def nll(a,t):return -a.clamp_min(1.e-7).log().gather(-1,t.unsqueeze(-1)).mean()
def objective(net,local,arm,base,extra,gain,alarm,shift,gate):
    reward,risk,turn,joint=net(local,arm,base,extra)
    return (nll(reward,gain)+.65*F.binary_cross_entropy(risk,alarm)
          +.35*F.binary_cross_entropy(turn[:,1:],shift[:,1:])+.32*nll(joint[:,1:],gate[:,1:]))

def plan():
    info=read(FOLDER/"fit.json")
    assert info["sha"]==digest(FOLDER/"fit.npz") and info["code"]==digest(ROOT/"fuse294_fields.py")
    return dict(fit=digest(FOLDER/"fit.json"),source={k:digest(ROOT/k) for k in (
         "fuse294_net.py","fuse294_fields.py","stable294_policy.py","stable294_data.py",
         "results/stable294/model/history.onnx","results/stable294/routes/route.onnx","results/stable294/far/gate.onnx",
         "results/reserve/model/back_greedy.npz","results/reserve/model/back_late.npz")},
         epochs=EPOCHS,seeds=list(SEEDS),outputs=list(OUTPUTS),modes=list(NAMES),validation="whole board % 5 == 0",
         reuse="Train one stage on stable294 fixed, noise only. All upstream models frozen, no fuse294 matches permitted.")
def train(mode):
    assert read(LOCK)==plan() and mode in NAMES
    file=FOLDER/(mode+".onnx")
    if file.exists():raise FileExistsError(file)
    if not torch.cuda.is_available():raise RuntimeError("GPU required")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with np.load(FOLDER/"fit.npz") as f:
        data=[torch.from_numpy(f[k]).cuda() for k in (*INPUTS,*TARGETS)]
        fold=f["board"]%5==0
    fit,val=[torch.as_tensor(np.flatnonzero(m),device="cuda") for m in (~fold,fold)]
    stats={}
    for key1,key2,idx in (("mu","sd",0),("xm","xs",3),("am","astd",1)):
        v=data[idx][fit].flatten(0,-2)
        stats[key1],stats[key2]=v.mean(0),v.std(0).clamp_min(.02)
    runs=[];nets=[];start=time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Critic(stats,mode).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        loss=[]
        for epoch in range(EPOCHS):
            model.train()
            for ix in fit[torch.randperm(len(fit),device="cuda")].split(512):
                opt.zero_grad(set_to_none=True)
                value=objective(model,*(v[ix] for v in data))
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            model.eval()
            with torch.no_grad():
                error=sum(float(objective(model,*(v[ix] for v in data)))*len(ix) for ix in val.split(768))/len(val)
            if not np.isfinite(error):raise ValueError("loss")
            if not loss or error<min(loss):best=copy.deepcopy(model.state_dict())
            loss.append(error)
        model.load_state_dict(best)
        nets.append(model.eval())
        runs.append(dict(seed=seed,best=1+int(np.argmin(loss)),validation=loss))
        print(mode,seed,min(loss),time.monotonic()-start,flush=True)
    group=Bag(nets).eval()
    with torch.no_grad():
        obs=[v[val[::max(1,len(val)//96)][:96]] for v in data[:4]]
        truth={k:a.cpu().numpy() for k,a in zip((*INPUTS,*OUTPUTS),(*obs,*group(*obs)))}
    torch.onnx.export(group.cpu(),tuple(v[:1].cpu() for v in obs),str(file),opset_version=17,dynamo=False,
        input_names=list(INPUTS),output_names=list(OUTPUTS),dynamic_axes={k:{0:"n"} for k in (*INPUTS,*OUTPUTS)})
    from strategy_v2.lanes_live import session
    check=session(FOLDER,file.name,dict(onnx=digest(file)),"onnx")
    errors=[]
    for n in (1,17,96):
        out=check.run(list(OUTPUTS),{k:truth[k][:n] for k in INPUTS})
        errors.append(max(float(abs(x-truth[k][:n]).max()) for x,k in zip(out,OUTPUTS)))
    assert max(errors)<.0003
    dst=FOLDER/(mode+"_ref.npz")
    np.savez_compressed(dst,**truth)
    meta=dict(onnx=digest(file),errors=errors,sample=digest(dst),runs=runs,plan=digest(LOCK),
        size=file.stat().st_size,count=sum(p.numel() for p in group.parameters()),seconds=time.monotonic()-start,
        gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),train=len(fit),validation=len(val))
    save(FOLDER/(mode+".json"),meta)
    print(mode,meta["count"],len(fit),len(val),meta["seconds"],errors)
if __name__=="__main__":
    if sys.argv[1]=="lock":
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,plan());print(digest(LOCK))
    else:train(sys.argv[1])
