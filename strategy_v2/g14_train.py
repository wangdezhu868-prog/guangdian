"""GPU fit only on completed G11 and G12 baseline starts."""
import copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.g14_design import ROOT,OUT,load,plan,sha
from strategy_v2.pulse_data import save

class Actor(nn.Module):
    def __init__(self,mu,sigma):
        super().__init__()
        self.register_buffer("center",mu)
        self.register_buffer("scale",sigma)
        self.embed=nn.Sequential(nn.Linear(53,48),nn.SiLU())
        self.recurrent=nn.GRU(48,64,batch_first=True)
        self.out=nn.Sequential(nn.Linear(112,80),nn.SiLU(),nn.Dropout(.15),nn.Linear(80,15))
    def forward(self,x):
        x=self.embed(((x-self.center)/self.scale).clamp(-6.,6.))
        h=self.recurrent(x)[0][:,-1]
        return torch.split(self.out(torch.cat((h,x[:,-1]),1)),[3,6,6],1)

def loss(model,x,y,d):
    outcome,a,b=model(x)
    return F.cross_entropy(outcome,y)+.45*F.cross_entropy(a,d[:,0])+.45*F.cross_entropy(b,d[:,1])

class Ensemble(nn.Module):
    def __init__(self,models):
        super().__init__()
        self.models=nn.ModuleList(models)
    def forward(self,x):
        return torch.stack([torch.cat([v.softmax(1) for v in m(x)],1) for m in self.models]).mean(0)

def train():
    start=time.monotonic()
    assert load(OUT/"plan.json")==plan()
    if (OUT/"train.json").exists():raise FileExistsError("frozen model")
    info=load(OUT/"input.json")
    assert sha(OUT/"input.npz")==info["samples"] and sha(ROOT/"g14_data.py")==info["code"]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with np.load(OUT/"input.npz",allow_pickle=False) as q:
        ids=q["board"]
        x=torch.tensor(q["x"],device="cuda")
        y=torch.tensor(q["y"],device="cuda").long()
        d=torch.tensor(q["d"],device="cuda").long()
    tr,val=[torch.as_tensor(np.flatnonzero(mask),device="cuda") for mask in (ids%5!=0,ids%5==0)]
    center=x[tr].mean((0,1))
    scale=x[tr].std((0,1)).clamp_min(.001)
    members=[];runs=[]
    for seed in (309,510):
        torch.manual_seed(seed)
        actor=Actor(center,scale).cuda()
        optim=torch.optim.AdamW(actor.parameters(),lr=.0022,weight_decay=.015)
        curve=[]
        for ep in range(24):
            actor.train()
            for k in tr[torch.randperm(len(tr),device="cuda")].split(512):
                optim.zero_grad(set_to_none=True)
                l=loss(actor,x[k],y[k],d[k])
                l.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),1.)
                optim.step()
            actor.eval()
            with torch.no_grad():
                score=float(loss(actor,x[val],y[val],d[val]))
            assert np.isfinite(score)
            if not curve or score<min(curve):best=copy.deepcopy(actor.state_dict())
            curve.append(score)
        actor.load_state_dict(best)
        members.append(actor.eval())
        runs.append(dict(seed=seed,curve=curve,epoch=int(np.argmin(curve))+1))
        print(seed,min(curve),runs[-1]["epoch"],flush=True)
    m=Ensemble(members).eval()
    with torch.no_grad():
        example=x[val[::max(1,len(val)//64)][:64]]
        reference=m(example).cpu().numpy()
    path=OUT/"risk.onnx"
    torch.onnx.export(m.cpu(),(example[:1].cpu(),),str(path),opset_version=17,dynamo=False,
            input_names=["x"],output_names=["forecast"],dynamic_axes={"x":{0:"n"},"forecast":{0:"n"}})
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])
    ex=example.cpu().numpy()
    err=max(float(abs(session.run(None,{"x":ex[:i]})[0]-reference[:i]).max()) for i in (1,8,len(ex)))
    assert err<1.e-4
    np.savez_compressed(OUT/"example.npz",x=ex,forecast=reference)
    record=dict(onnx=sha(path),source=sha(ROOT/"g14_train.py"),inputs=sha(OUT/"input.json"),
       sample=sha(OUT/"example.npz"),train=len(tr),val=len(val),boards=np.unique(ids).tolist(),runs=runs,error=err,
       constant=float((y[tr]==1).float().mean()),parameters=sum(p.numel() for p in m.parameters()),
       device=torch.cuda.get_device_name(),seconds=time.monotonic()-start)
    save(OUT/"train.json",record)
    print(len(tr),len(val),err,record["seconds"])
if __name__=="__main__":train()
