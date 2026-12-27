"""Multi-task behaviour model and response-conditioned plan values.
Uses local histories (LIAM), a prior and recent evidence (ToMnet), conditional
futures (Trajectron++) and paired interventions (Jaques et al.). No agent ID.
"""
import copy,time,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.reply294_trial import ROOT,MODEL,LOCK,read,digest,save
from strategy_v2.reply294_policy import IN,OUTPUT
SEEDS=(771,461)
TARGET=["prev","xy","vel","pair","loc","signs","displaced","returns","risk"]
def scaled(x):
    return torch.cat((3.*x[...,2:3],x[...,3:4],.9*x[...,4:6]),-1)
class Response(nn.Module):
    def __init__(self,control=False):
        super().__init__()
        self.control=control
        self.past=nn.Sequential(nn.Linear(58,48),nn.SiLU())
        self.memory=nn.GRU(48,48,batch_first=True)
        self.remote=nn.Sequential(nn.Linear(55,64),nn.SiLU(),nn.Linear(64,9))
        self.observation=nn.Sequential(nn.Linear(66,48),nn.SiLU())
        self.current=nn.GRU(48,64,batch_first=True)
        self.piece=nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,32))
        self.query=nn.Linear(64,64)
        self.combine=nn.Sequential(nn.Linear(64+48+96+17+48+5+4+4,160),nn.SiLU(),nn.Dropout(.12))
        self.prob=nn.Linear(160,15+150)
        self.motion=nn.Linear(160,12+12+4)
        self.value=nn.Sequential(nn.Linear(160+12+12+4+6,144),nn.SiLU(),nn.Dropout(.10),nn.Linear(144,9*5*4+9))
    def forward(self,x,p,h,past):
        # Pre-decision prior is blind to the more recent frames and stage.
        hist=self.memory(self.past(past))[0][:,-1]
        v=self.remote(torch.cat((hist,h[:,10:]),1))
        pos=scaled(past[:,-1])
        prior=torch.cat((pos[:,:2]+v[:,5:7],v[:,7:9]),1)
        direction=v[:,:5].softmax(-1)
        now=scaled(x[:,-1])
        innovation=now-prior
        frames=self.observation(x)
        cur=self.current(frames)[0][:,-1]
        cells=self.piece(p);exists=p[:,:,13:14]
        att=(self.query(cur).reshape(-1,2,32)@cells.transpose(1,2))*(32**-.5)
        alpha=(att+(exists.transpose(1,2)-1.)*10000.).softmax(-1)
        pooled=(alpha@(cells*exists)).flatten(1)
        witness=torch.cat((hist,direction,prior,innovation),1)
        if self.control:witness=witness*0.
        joint=self.combine(torch.cat((cur,frames[:,-1],pooled,(cells*exists).sum(1)/6.,h,witness),1))
        a=self.prob(joint)
        original=a[:,:15].reshape(-1,3,5).softmax(-1)
        ab=(original[:,None,:,:,None]*a[:,15:].reshape(-1,2,3,5,5).softmax(-1)).flatten(-2)
        turn=(1.-ab[:,:,:,::6].sum(-1)).clamp(0.,1.)
        b=self.motion(joint)
        predicted=now[:,None,None,:2]+b[:,:12].reshape(-1,3,2,2)
        effect=b[:,12:24].reshape(-1,2,2,3).softmax(-1)
        displaced=b[:,24:].reshape(-1,2,2).sigmoid()
        consequence=torch.cat([y.flatten(1) for y in (predicted,effect,displaced,turn)],1)
        if self.control:consequence=consequence*0.
        z=self.value(torch.cat((joint,consequence),1))
        # Row is the immediate action. At 105 column is a tentative 111 action. At 111 no further moves.
        direct=z[:,:45].reshape(-1,3,3,5).softmax(-1)
        risk=z[:,45:54].reshape(-1,3,3).sigmoid()
        conditional=z[:,54:].reshape(-1,3,3,3,5).softmax(-1)
        neutral=effect.new_zeros((effect.size(0),1,3))
        ref=torch.cat((neutral[:,:,:1],neutral[:,:,:1]+1.,neutral[:,:,:1]),-1)
        events=torch.cat((ref,effect[:,:,0]),1)
        returns=(conditional*events[:,:,None,:,None]).sum(3)
        return direction,prior,original,ab,turn,predicted,effect,displaced,returns,direct,risk,conditional

def ce(out,y):
    return -out.clamp_min(1.e-7).log().gather(-1,y.long().unsqueeze(-1)).mean()
def huber(x,y):return F.smooth_l1_loss(x,y,beta=.15)
def objective(net,x,p,h,past,prev,xy,vel,pair,loc,signs,displaced,returns,risk):
    direction,prior,original,ab,turn,movement,effect,far,score,direct,danger,conditional=net(x,p,h,past)
    cost=ce(direct,returns)+.5*F.binary_cross_entropy(danger,risk)
    if net.control:return cost
    # Labels used to supervise the corresponding conditional branch, never appended to the input.
    y=torch.cat((torch.ones_like(signs[:,:1,0]),signs[:,:,0]),1)
    leaf=conditional.gather(3,y[:,:,None,None,None].expand(-1,-1,3,1,5)).squeeze(3)
    change=(pair//5!=pair%5).float()
    anticipation=ce(direction,prev)+huber(prior[:,:2],xy)+huber(prior[:,2:],vel)
    response=(.85*ce(original,pair[:,0]//5)+.7*ce(ab,pair)+.3*F.binary_cross_entropy(turn,change)
        +.65*ce(effect,signs)+.4*F.binary_cross_entropy(far,displaced)+huber(movement,loc))
    return cost+.50*anticipation+response+.8*ce(leaf,returns)+ce(score,returns)
class Pair(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)
    def forward(self,x,p,h,past):
        y=[m(x,p,h,past)[:-1] for m in self.nets]
        return tuple(torch.stack(c).mean(0) for c in zip(*y))

def train(control=False):
    start=time.monotonic()
    prefix="blind" if control else "full"
    out=MODEL/(prefix+".json")
    if out.exists():raise FileExistsError(out)
    assert read(MODEL/"design.json")==design()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with np.load(MODEL/"learn.npz",allow_pickle=False) as h:
        board=h["board"];late=h["h"][:,-1]>0
        data=[]
        for key in IN+TARGET:
            u=h[key]
            if key in ("returns","risk"):
                u=u.reshape(-1,3,3)
                u[late]=u[late].transpose(0,2,1)
                assert (u[late]==u[late,:,:1]).all()
            data.append(torch.as_tensor(u,device="cuda"))
    tr,val=[torch.as_tensor(np.flatnonzero(k),device="cuda") for k in (board%5!=0,board%5==0)]
    result=[];models=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Response(control).cuda()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0026,weight_decay=.013)
        curve=[]
        for epoch in range(16):
            net.train()
            for i in tr[torch.randperm(len(tr),device="cuda")].split(768):
                optimizer.zero_grad(set_to_none=True)
                loss=objective(net,*(c[i] for c in data))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                score=sum(float(objective(net,*(c[i] for c in data)))*len(i) for i in val.split(768))/len(val)
            assert np.isfinite(score)
            if not curve or score<min(curve):best=copy.deepcopy(net.state_dict())
            curve.append(score)
            if epoch%4==3:print(prefix,seed,epoch+1,round(score,5),round(time.monotonic()-start,2),flush=True)
        net.load_state_dict(best);models.append(net.eval())
        result.append(dict(seed=seed,history=curve,best=1+int(np.argmin(curve))))
    group=Pair(models).eval()
    with torch.no_grad():
        rows=val[::max(1,len(val)//96)][:96]
        obs=tuple(k[rows] for k in data[:4])
        truth={k:v.detach().cpu().numpy() for k,v in zip(IN+OUTPUT,(*obs,*group(*obs)))}
    p=MODEL/(prefix+".onnx")
    torch.onnx.export(group.cpu(),tuple(k[:1].cpu() for k in obs),str(p),opset_version=17,dynamo=False,
        input_names=IN,output_names=OUTPUT,dynamic_axes={k:{0:"n"} for k in IN+OUTPUT})
    from strategy_v2.lanes_live import session
    check=session(MODEL,p.name,dict(onnx=digest(p)),"onnx")
    errors=[]
    for n in (1,7,96):
        ans=check.run(OUTPUT,{k:truth[k][:n] for k in IN})
        errors.append(max(float(abs(t-truth[k][:n]).max()) for k,t in zip(OUTPUT,ans)))
    assert max(errors)<.0003,errors
    sample=MODEL/(prefix+"_check.npz")
    np.savez_compressed(sample,**truth)
    report=dict(samples=digest(sample),onnx=digest(p),plan=digest(MODEL/"design.json"),parameters=sum(a.numel() for a in group.parameters()),
                elapsed=time.monotonic()-start,device=torch.cuda.get_device_name(),errors=errors,runs=result)
    save(out,report)
    print(prefix,report["parameters"],report["elapsed"],errors)
def design():
    src=read(MODEL/"data.json")
    assert src["lock"]==digest(LOCK) and src["source"]==digest(ROOT/"reply294_data.py") and src["sha"]==digest(MODEL/"learn.npz")
    return dict(code={k:digest(ROOT/("reply294_"+k+".py")) for k in ("net","policy","data")},
        data=digest(MODEL/"data.json"),seeds=list(SEEDS),split="board mod 5 == 0 validation",
        primary="reply: average planned neural response advantage and frozen whole tree advantage, no contribution from labels. At 105 compare each action with its own best deferred option vs best wait plan. Recompute only on actual observed branch at 111. Threshold > .025, cost .15 excess warnings. At 111 average over redundant columns. Freshness mandatory.",
        controls="same old controller at 102. whole, no second, no third, reply, open-loop reply, direct readout, full only, separate masked-history direct model, ExtraTrees on previous data. Held tests evaluated only after comparison lock.",
        position="At 105 prior uses uniform t=96:0.6:102 and 102 action. At 111 prior uses t=102:0.3:105 and two actions. Current 11 frames, 32 tracks and stage. Offset versus extending the controller at t+3 or t+6. Signed +x means towards opponent home. No side identity, opponent name or score input.")
if __name__=="__main__":
    k=sys.argv[1]
    if k=="freeze":
        f=MODEL/"design.json"
        if f.exists():raise FileExistsError(f)
        save(f,design())
    elif k in ("full","blind"):train(k=="blind")
    else:raise ValueError(k)
