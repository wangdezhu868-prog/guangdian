"""Temporal convolution + direct future prediction (DFP). Two independent seeds.
See the method note for differences from TCN, DFP, LIAM and COMA. No actor gets a referee channel.
"""
import sys,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.stable294_data import TARGET,OUTPUT,IN,MODEL,ROOT,read,save,digest

SEEDS=(937,2117)
class Block(nn.Module):
    """Left padding only. The last vector uses features at or before the 102 s cut."""
    def __init__(self,d):
        super().__init__()
        self.left=d*2
        self.conv=nn.Conv1d(32,32,3,dilation=d)
        self.out=nn.Conv1d(32,32,1)
    def forward(self,v):
        return v+self.out(F.silu(self.conv(F.pad(v,(self.left,0)))))
class Net(nn.Module):
    def __init__(self,short=False):
        super().__init__()
        self.short=short
        self.seq=nn.Sequential(nn.Conv1d(58,32,1),*[Block(i) for i in (1,2,4,8,16)])
        self.old=nn.GRU(58,48,batch_first=True)
        self.forecast=nn.Sequential(nn.Linear(87,72),nn.SiLU(),nn.Linear(72,7))
        self.recent=nn.GRU(66,64,batch_first=True)
        self.piece=nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,32))
        self.query=nn.Linear(64,96)
        self.mix=nn.Sequential(nn.Linear(64+66+96+32+17+80+9,192),nn.SiLU(),nn.Dropout(.10))
        self.motion=nn.Linear(192,165)
        self.tail=nn.Sequential(nn.Linear(192+15+30+6,160),nn.SiLU(),nn.Linear(160,9*14))
    def forward(self,x,p,h,past,long):
        # Older-only prediction, previous actions and window ID. Stage and new frames are withheld here.
        h0=self.seq(long.transpose(1,2))[:,:,-1]
        if self.short:h0=h0*0.
        mem=torch.cat([h0,self.old(past)[0][:,-1]],1)
        base=self.forecast(torch.cat((mem,h[:,10:]),1))
        orig=base[:,:5].softmax(-1)
        before=past[:,-1,2:4];now=x[:,-1,2:4]
        prior=base[:,5:]+torch.stack((3.*before[:,0],before[:,1]),-1)
        innovation=torch.stack((3.*now[:,0],now[:,1]),-1)-prior
        v=self.recent(x)[0][:,-1]
        pieces=self.piece(p);mask=p[:,:,13:14]
        att=self.query(v).reshape(-1,3,32)@pieces.transpose(1,2)*(32**-.5)
        att=(att+(mask.transpose(1,2)-1.)*10000.).softmax(-1)
        tokens=(att@(pieces*mask)).flatten(1)
        scene=self.mix(torch.cat((v,x[:,-1],tokens,(pieces*mask).sum(1)/6,h,mem,orig,prior,innovation),1))
        z=self.motion(scene)
        natural=z[:,:15].reshape(-1,3,5).softmax(-1)
        paired=natural[:,None,:,:,None]*z[:,15:].reshape(-1,2,3,5,5).softmax(-1)
        change=1.-paired.flatten(-2)[:,:,:,::6].sum(-1)
        other=paired.sum(-2)
        u=self.tail(torch.cat((scene,natural.flatten(1),other.flatten(1),change.flatten(1)),1)).reshape(-1,3,3,14)
        reward=u[:,:,:,:5].softmax(-1)
        danger=u[:,:,:,5].sigmoid()
        flows=F.softplus(u[:,:,:,6:10])
        # Conditional average loss due to a move coinciding with a changed command.
        loss=u[:,:,:,10].sigmoid()
        result=u[:,:,:,11:].softmax(-1)
        return orig,prior,natural,paired.flatten(-2),change.clamp(0.,1.),reward,danger,flows,loss,result

def ce(y,v):return -y.clamp_min(1.e-7).log().gather(-1,v.unsqueeze(-1)).mean()
def objective(net,x,p,h,past,long,before,where,pairs,gain,alarm,flows,turn_loss,final):
    orig,prior,natural,paired,change,reward,danger,move,cost,win=net(x,p,h,past,long)
    altered=(pairs//5!=pairs%5).float()
    event=torch.cat((torch.zeros_like(altered[:,:1,1]),altered[:,:,1]),1)[:,:,None].expand_as(cost)
    adverse=(F.binary_cross_entropy(cost,turn_loss,reduction="none")*event).sum()/(event.sum()+1.)
    forecast=ce(orig,before)+F.smooth_l1_loss(prior,where,beta=.15)
    reaction=ce(natural,pairs[:,0]//5)+ce(paired,pairs)+.5*F.binary_cross_entropy(change,altered)
    utility=ce(reward,gain)+.6*ce(win,final)+.6*F.binary_cross_entropy(danger,alarm)+.25*adverse
    # Each channel is non-negative points / 10. Poisson loss estimates conditional mean.
    flow=(move-flows*move.clamp_min(1.e-7).log()).mean()
    return .45*forecast+.75*reaction+utility+.80*flow

class Group(nn.Module):
    def __init__(self,models):
        super().__init__();self.nets=nn.ModuleList(models)
    def forward(self,x,p,h,past,long):
        return tuple(torch.stack(a,1) for a in zip(*[m(x,p,h,past,long) for m in self.nets]))

def plan():
    fit=read(MODEL/"fit.json")
    assert fit["code"]==digest(ROOT/"stable294_data.py") and fit["sha"]==digest(MODEL/"fit.npz")
    return dict(inputs=IN,outputs=OUTPUT,labels=TARGET,seeds=list(SEEDS),epochs=15,split="held out board % 5 == 0",sources={
        k:digest(ROOT/k) for k in ("stable294_data.py","stable294_net.py","both294_data.py","stable294_policy.py",
        "reserve_inputs.py","pulse_data.py","results/stable294/model/fit.json")})
def train(short=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    name="short" if short else "history"
    assert plan()==read(MODEL/"net.json")
    if (MODEL/(name+".json")).exists():raise FileExistsError(name)
    clock=time.monotonic()
    with np.load(MODEL/"fit.npz") as a:
        test=a["board"]%5==0
        rows=[torch.as_tensor(a[k],device="cuda") for k in IN+TARGET]
    fit,val=[torch.as_tensor(np.flatnonzero(m),device="cuda") for m in (~test,test)]
    nets=[];runs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Net(short).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0023,weight_decay=.012)
        loss=[]
        for epoch in range(15):
            net.train()
            for ix in fit[torch.randperm(len(fit),device="cuda")].split(768):
                opt.zero_grad(set_to_none=True)
                y=objective(net,*(a[ix] for a in rows));y.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            with torch.no_grad():
                score=sum(float(objective(net,*(a[ix] for a in rows)))*len(ix) for ix in val.split(768))/len(val)
            if not np.isfinite(score):raise ValueError("non-finite test")
            if not loss or score<min(loss):weights=copy.deepcopy(net.state_dict())
            loss.append(score)
            if epoch%3==2:print(name,seed,epoch+1,round(score,6),round(time.monotonic()-clock,2),flush=True)
        net.load_state_dict(weights)
        nets.append(net.eval())
        runs.append(dict(seed=seed,loss=loss,best=1+int(np.argmin(loss))))
    group=Group(nets).eval()
    with torch.no_grad():
        obs=[a[val[::max(1,len(val)//96)][:96]] for a in rows[:len(IN)]]
        truth={k:a.detach().cpu().numpy() for k,a in zip(IN+OUTPUT,(*obs,*group(*obs)))}
    path=MODEL/(name+".onnx")
    torch.onnx.export(group.cpu(),tuple(k[:1].cpu() for k in obs),str(path),opset_version=17,dynamo=False,
        input_names=IN,output_names=OUTPUT,dynamic_axes={k:{0:"n"} for k in IN+OUTPUT})
    from strategy_v2.lanes_live import session
    check=session(MODEL,path.name,dict(onnx=digest(path)),"onnx")
    errors=[]
    for n in (1,17,96):
        out=check.run(OUTPUT,{k:truth[k][:n] for k in IN})
        errors.append(max(float(abs(x-truth[k][:n]).max()) for k,x in zip(OUTPUT,out)))
    assert max(errors)<.0003
    dst=MODEL/(name+"_test.npz")
    np.savez_compressed(dst,**truth)
    meta=dict(onnx=digest(path),errors=errors,sample=digest(dst),runs=runs,plan=digest(MODEL/"net.json"),
        size=path.stat().st_size,count=sum(p.numel() for p in group.parameters()),seconds=time.monotonic()-clock,
        gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    save(MODEL/(name+".json"),meta)
    print(name,meta["count"],meta["seconds"],errors)
if __name__=="__main__":
    name=sys.argv[1]
    if name=="lock":
        if (MODEL/"net.json").exists():raise FileExistsError(name)
        save(MODEL/"net.json",plan())
    elif name in ("history","short"):train(name=="short")
    else:raise ValueError(name)
