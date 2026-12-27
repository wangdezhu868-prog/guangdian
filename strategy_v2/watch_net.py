"""Torch GRU observer with auxiliary dense scoreboard labels and action-conditional heads.
See Jaques et al. ICML 2019 and sequential_social_dilemma_games/models/moa_lstm.py.
This is supervised on matched rollouts. No influence reward is added to actual wins.
"""
import time,copy,sys
import numpy as np,torch
import onnxruntime as ort
from torch import nn
from torch.nn import functional as F
from strategy_v2.watch_data import load_train,load
from strategy_v2.watch_collect import setup,OUT,ROOT,digest,read,save
from strategy_v2.watch_rule import recommendations

MODEL=OUT/"model"
PLAN=OUT/"fit_plan.json"
SEEDS=(361,472,583)
NAMES=["status","branch","motion","turn","risk"]
EPOCHS=22
def design():
    return dict(source={k:digest(ROOT/k) for k in ("watch_net.py","watch_data.py","watch_rule.py")},
        sim=setup(),seeds=list(SEEDS),epochs=EPOCHS,validation="board%5=0, complete trees",
        terms="Lead/tie/behind every 0.6s with true score and dense observations only in loss. Other heads at 102s. No labels used during inference.",
        control="Veto the prior 102s release unless P(lead)<0.30 and P(behind)>P(lead). Secondary: swing. Frozen before holdout.",
        horizon=[1.2,3.,6.],commands=["stop","home","attack","up","down"],actions=["read","probe","direct"],
        status=["behind","tied","ahead"],loss="dense status CE, 102s status CE, conditional terminal WDL CE, three command CE, change and contact BCE, dense score regression",
        baseline="same body without temporal recurrence, independently fitted; prior flow from the last row")

class Observer(nn.Module):
    def __init__(self,temporal=True):
        super().__init__()
        self.temporal=temporal
        self.project=nn.Sequential(nn.Linear(58,64),nn.SiLU())
        self.history=nn.GRU(64,64,batch_first=True) if temporal else nn.Sequential(nn.Linear(64,64),nn.SiLU())
        self.current=nn.Linear(64,5)
        self.context=nn.Sequential(nn.Linear(64+58,96),nn.SiLU(),nn.Dropout(.1))
        self.action=nn.Linear(96,3*19+6)
    def forward(self,x):
        h=self.project(x)
        z=self.history(h)[0] if self.temporal else self.history(h)
        state=self.current(z)
        joint=self.context(torch.cat((z[:,-1],x[:,-1]),-1))
        outputs=self.action(joint)
        a=outputs[:,:57].reshape(-1,3,19)
        return state,a[:,:,:3],a[:,:,3:18].reshape(-1,3,3,5),outputs[:,57:].reshape(-1,2,3),a[:,:,18]

def infer(model,x):
    s,b,c,y,r=model(x)
    return s[:,-1,:3].softmax(-1),b.softmax(-1),c.softmax(-1),y.sigmoid(),r.sigmoid()

class Ensemble(nn.Module):
    def __init__(self,temporal=True,n=3):
        super().__init__()
        self.members=nn.ModuleList(Observer(temporal) for _ in range(n))
    def forward(self,x):
        out=[infer(m,x) for m in self.members]
        return tuple(torch.stack(t).mean(0) for t in zip(*out))

def dataset(d,mask):
    x=d["x"][mask]
    motion=d["direction"][mask,:3]
    return tuple(torch.as_tensor(v,device="cuda") for v in (
        x,d["status"][mask],d["truth"][mask]/10.,d["outcome"][mask,:3],motion,
        (motion[:,1:]!=motion[:,:1]).astype("float32"),d["alerts"][mask,:3].astype("float32")))

def ce(a,y):
    return F.cross_entropy(a.reshape(-1,a.shape[-1]),y.reshape(-1).long())
def losses(model,d):
    x,y,num,bb,cc,yy,rr=d
    s,b,c,t,r=model(x)
    dense=ce(s[:,:,:3],y)
    status=ce(s[:,-1,:3],y[:,-1])
    score=F.smooth_l1_loss(s[:,:,3:],num.float(),beta=.25)
    branch=ce(b,bb)
    cmd=ce(c,cc)
    turn=F.binary_cross_entropy_with_logits(t,yy)
    risk=F.binary_cross_entropy_with_logits(r,rr)
    return 1.7*dense+.55*status+.6*score+.45*branch+.55*cmd+.45*turn+.2*risk

def fit(one,train,val,seed):
    optim=torch.optim.AdamW(one.parameters(),lr=.003,weight_decay=.005)
    keep=None;best=float("inf");hist=[]
    rng=torch.Generator(device="cuda").manual_seed(seed)
    for epoch in range(EPOCHS):
        one.train()
        for idx in torch.randperm(len(train[0]),generator=rng,device="cuda").split(96):
            optim.zero_grad(set_to_none=True)
            total=losses(one,[v[idx] for v in train])
            total.backward()
            torch.nn.utils.clip_grad_norm_(one.parameters(),1.)
            optim.step()
        one.eval()
        with torch.no_grad():v=float(losses(one,val).item())
        hist.append(v)
        if v<best:
            best=v;keep=copy.deepcopy(one.state_dict())
    one.load_state_dict(keep)
    return dict(loss=hist,selected=int(np.argmin(hist))+1)

def classify(model,d):
    with torch.no_grad():
        return [v.cpu().numpy() for v in model(d[0])]
def export(net,inputs,p):
    net=net.cpu().eval()
    torch.onnx.export(net,(inputs[:1].cpu(),),str(p),opset_version=17,dynamo=False,input_names=["x"],
             output_names=NAMES,dynamic_axes={name:{0:"batch"} for name in ["x"]+NAMES})
    session=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"],sess_options=options())
    xs=inputs[:47].cpu()
    outputs=session.run(NAMES,{"x":xs.numpy()})
    with torch.no_grad():
        err=max(float(np.max(abs(t.numpy()-e))) for t,e in zip(net(xs),outputs))
    assert err<1e-4
    return dict(sha=digest(p),parameters=sum(p.numel() for p in net.parameters()),max_error=err)
def options():
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    return opt

def open_net(folder=MODEL):
    info=read(folder/"fit.json")
    assert info["plan"]==digest(PLAN) and design()==read(PLAN)
    assert digest(folder/"weights.pt")==info["weights"]
    net=Ensemble()
    net.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cpu"))
    return net.eval().cuda()

def main():
    assert design()==read(PLAN)
    assert not (MODEL/"fit.json").exists()
    torch.set_num_threads(2)
    root=MODEL
    root.mkdir(parents=True,exist_ok=True)
    xs,train,val=load_train()
    t0=time.monotonic()
    info=dict(plan=digest(PLAN),gpu=torch.cuda.get_device_name(),train=int(train.sum()),val=int(val.sum()),
              inputs={k:digest(OUT/k/"manifest.json") for k in ("train","random")})
    assert not set(xs["board"][train])&set(xs["board"][val])
    a,b=dataset(xs,train),dataset(xs,val)
    for tag in ("gru","single"):
        net=Ensemble(tag=="gru").cuda()
        info[tag]=[]
        for i,seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            one=Observer(tag=="gru").cuda()
            stats=fit(one,a,b,seed)
            net.members[i].load_state_dict(one.state_dict())
            info[tag].append(stats)
            print(tag,seed,stats["selected"],min(stats["loss"]),round(time.monotonic()-t0,3),flush=True)
        net.eval()
        pred=classify(net,b)
        y=b[1][:,-1].cpu().numpy()
        info[tag+"_val_acc"]=float(np.mean(pred[0].argmax(-1)==y))
        if tag=="gru":
            torch.save(net.state_dict(),root/"weights.pt")
            info["weights"]=digest(root/"weights.pt")
        info[tag+"_export"]=export(net,b[0],root/(tag+".onnx"))
    info["seconds"]=time.monotonic()-t0
    save(root/"fit.json",info)

if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        OUT.mkdir(exist_ok=True,parents=True)
        assert not PLAN.exists()
        save(PLAN,design())
    elif sys.argv[1:]==["fit"]:main()
    else:raise ValueError("freeze or fit")
