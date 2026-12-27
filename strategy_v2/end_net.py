"""Backward fitted two-decision policy, with layout-wise out-of-fold continuation targets.
Dueling: https://proceedings.mlr.press/v48/wangf16.html
Sampled advantage supervision: https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/pytorch/deep_cfr.py
This is NOT an equilibrium solver. All chosen descendants are actually simulated.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.end_collect import DOMAINS,OUT,ROOT,sources,read,digest,save,tiebreak,TIMES,RIVALS
from strategy_v2.mind_net import cls,load_model,OUT as MIND

MODEL=OUT/"model"
WIDTH=429
# Last frame, 152-D context, recent movement/board changes and earlier tactic.
PRIOR=6*13
MEMBERS=3
EPOCHS=18
CUT=.015
def spec():
    return dict(decisions=list(TIMES),trunks=MEMBERS,epochs=EPOCHS,cut=CUT,
       sha=digest(Path(__file__)),prior=digest(MIND/"model"/"ensemble.pt"),sim=sources(),
       method="Same 9 leaves per starting history. Second decision trained with observed final wins. First uses 3-fold cross-fitted second-stage actions. Advantage contrasts, direction and change supervision. Same board never crosses partitions.",
       split="layout index mod 10 = 0..6 train; 7 validation; 8..9 holdout. Complete trees only.",
       primary="Both decisions, fixed margin 0.015 and 0.5 ensemble std vs read/read. Final wins, stratified paired board bootstrap. No test-time label/role. Reconfirm on fresh closed-loop starts before promoting.")
def check_tree(name,smoke=False):
    seed,dr,n=DOMAINS[name]
    p=OUT/name
    m=read(p/"manifest.json")
    assert m["files"]==sources() and m["sha"]==digest(p/"tree.pt")
    assert m["first_seed"]==seed and m["layouts"]==n and m["dr"]==dr
    assert m["pairs"]==[["read",r] for r in RIVALS] and m["times"]==list(TIMES)
    assert set(m)>=set(read(p/"design.json")) and all(m[k]==v for k,v in read(p/"design.json").items())
    for k,h in m["sha256"].items():assert digest(ROOT.parent/k)==h
    data=torch.load(p/"tree.pt",map_location="cpu",weights_only=True)
    M=2*n*len(RIVALS)
    assert data["x"].shape==(M,WIDTH) and data["y"].shape==(M,3,WIDTH)
    assert torch.equal(data["board"],seed+torch.arange(M)//2%n)
    assert torch.equal(data["side"],torch.arange(M)%2)
    assert torch.isfinite(data["x"]).all() and torch.isfinite(data["y"]).all()
    assert (data["a"][...,0]==torch.arange(3)[None,:,None]).all()
    assert (data["b"][...,0]==torch.arange(3)).all()
    assert (data["y"][:,:,418:421]==torch.eye(3)).all()
    assert (data["x"][:,418:421]==0.).all()
    assert (data["rival_a"]==data["rival_a"][:,:,:1]).all()
    rng=np.random.default_rng(seed+330)
    order=lambda:np.argsort(rng.random((3,M)),axis=0)
    first=order()
    assert np.array_equal(np.concatenate([v*3+order() for v in first]).T,data["order"].numpy())
    pt=data["points"][...,0]
    valid=pt>=0
    assert valid.sum().item()==m["valid"] and (data["health"][...,0][valid]==0).all()
    if not smoke:
        g,h=tiebreak(name,seed,dr,n)
        assert m["gold"]==h
        side=data["side"][:,None,None]
        margin=data["score"][...,0]-data["score"][...,1]
        reg=torch.where(margin==0,-1,torch.where(margin>0,side,1-side))
        assert (data["regular"][...,0][valid]==reg[valid]).all()
        final=torch.where(reg<0,torch.tensor(g["winner"])[:,None,None],reg)
        assert not (valid&(reg<0)&~torch.tensor(g["valid"],dtype=torch.bool)[:,None,None]).any()
        assert (pt[valid]==torch.where(final<0,.5,(final==side).float())[valid]).all()
    return data

def dataset(smoke=False):
    tags=("small",) if smoke else ("train","random")
    ds=[check_tree(k,smoke) for k in tags]
    d={k:torch.cat([v[k] for v in ds]).cuda() for k in ds[0]}
    d["ok"]=(d["points"][...,0]>=0).all((1,2))
    d["win"]=(d["points"][...,0]==1.).float()
    d["mov1"]=cls(d["rival_a"][:,:,0])
    d["mov2"]=cls(d["rival_b"])
    d["split"]=d["board"]%10
    d["train"]=d["ok"]&(d["split"]<7)
    d["fold"]=(d["board"]%10000)%3
    return d

def augment(x,prior):
    # Fixed GRU forecasts for 6 historical actions over 3 seconds, no oracle features.
    p=prior[:, :, 1].reshape(x.shape[0],-1)
    h=x[:,:256].reshape(x.shape[0],8,32)
    return torch.cat((h[:,-1],h[:,-1]-h[:,0],h[:,0:4].mean(1),x[:,256:],p),1)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        width=96+WIDTH-256+PRIOR
        self.register_buffer("mu",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.trunk=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.18),
                                 nn.Linear(96,64),nn.SiLU())
        self.response=nn.Linear(64,18)
        self.value=nn.Linear(64,1)
        self.adv=nn.Sequential(nn.Linear(64+18,48),nn.SiLU(),nn.Linear(48,3))
    def forward(self,x):
        h=self.trunk(((x-self.mu)/self.scale).clamp(-4.,4.))
        r=self.response(h).reshape(-1,3,6)
        d=r[:,:,:5].softmax(-1)
        c=r[:,:,5].sigmoid()
        a=self.adv(torch.cat((h,d.flatten(1),c),1))
        q=(self.value(h)+a-a.mean(1,keepdim=True)).sigmoid()
        return q,r,d,c

class Committee(nn.Module):
    def __init__(self,models=None):
        super().__init__()
        self.members=nn.ModuleList(models if models is not None else [Net() for _ in range(MEMBERS)])
    def forward(self,x):
        values=[m(x) for m in self.members]
        q,r,d,c=(torch.stack(a) for a in zip(*values))
        delta=q-q[:,:,:1]
        spread=((delta-delta.mean(0)).square().mean(0)+1e-9).sqrt()
        mean=q.mean(0)
        advantage=mean-mean[:,:1]-.5*spread
        return mean,advantage,d.mean(0),c.mean(0),spread

class Export(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,x,prior):
        return self.model(augment(x,prior))

def choose(adv,cut=CUT):
    j=adv.argmax(-1)
    return torch.where(adv.max(-1).values>cut,j,0)

def learn(x,w,y,keep,seed,epochs=EPOCHS,members=MEMBERS):
    x=x.reshape(-1,x.shape[-1])
    w=w.reshape(-1,3);y=y.reshape(-1,3)
    ids=torch.nonzero(keep.reshape(-1)).flatten()
    a=x[ids]
    assert len(a)>0 and len(keep.reshape(-1))==len(x)
    models=[]
    for m in range(members):
        torch.manual_seed(seed+10*m)
        net=Net().cuda()
        net.mu.copy_(a.mean(0));net.scale.copy_(a.std(0,unbiased=False).clamp(min=.035))
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.005,fused=True)
        lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
        for e in range(epochs):
            for jj in ids[torch.randperm(len(ids),device="cuda")].split(384):
                q,r,d,c=net(x[jj])
                t=w[jj];cmd=y[jj]
                z=q-t
                loss=z.square().mean() + 4*(z-z.mean(1,keepdim=True)).square().mean()
                loss=loss+.085*F.cross_entropy(r[:,:,:5].reshape(-1,5),cmd.reshape(-1))
                loss=loss+.045*F.binary_cross_entropy_with_logits(r[:,1:,5],(cmd[:,1:]!=cmd[:,:1]).float())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            lr.step()
        models.append(net.eval())
    return Committee(models).eval()

@torch.no_grad()
def inputs(d):
    prior=load_model(MIND/"model")
    def enc(x):
        a=x.reshape(-1,WIDTH)
        p=torch.cat([prior(batch.reshape(-1,8,32))[0] for batch in a[:,:256].split(1024)])
        return augment(a,p).view(*x.shape[:-1],-1),p
    return enc(d["x"]),enc(d["y"])

def fit(d,smoke=False):
    (x,p1),(y,p2)=inputs(d)
    keep=d["train"]
    M=len(x)
    def train2(mask,seed):
        return learn(y,d["win"],d["mov2"],mask[:,None].expand(-1,3),seed,
                     epochs=1 if smoke else EPOCHS,members=1 if smoke else MEMBERS)
    # Out-of-fold continuation. A board cannot choose its own winning leaf with hindsight.
    oof=torch.full((M,3),-1,device=x.device,dtype=torch.long)
    for f in range(3):
        val=keep&(d["fold"]==f)
        if not val.any():continue
        model=train2(keep&~val if not smoke else keep,801308+f*72)
        with torch.no_grad():oof[val]=choose(model(y[val].flatten(0,1))[1]).reshape(-1,3)
        print("continuation fold",f,int(val.sum()),flush=True)
    assert (oof[keep]>=0).all() and (oof[~keep]<0).all()
    targets=d["win"].gather(2,oof.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    first=learn(x,targets,d["mov1"],keep,219184,epochs=1 if smoke else EPOCHS,members=1 if smoke else MEMBERS)
    second=train2(keep,78129)
    return first,second,x,y,p1,p2,oof

def export(net,x,prior,dst):
    import onnxruntime as ort
    source=Export(net.cpu()).eval()
    x=x[:24].cpu().contiguous();prior=prior[:24].cpu().contiguous()
    with torch.no_grad():
        torch.onnx.export(source,(x[:1],prior[:1]),dst,dynamo=False,input_names=["x","prior"],
                          output_names=["win","adv","direction","change","sd"],opset_version=17)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        runtime=ort.InferenceSession(str(dst),sess_options=opt,providers=["CPUExecutionProvider"])
        peak=0.
        for i in range(len(x)):
            a,b=x[i:i+1],prior[i:i+1]
            y=source(a,b)
            test=runtime.run(None,{"x":a.numpy(),"prior":b.numpy()})
            peak=max(peak,max(float(np.abs(t.numpy()-z).max()) for t,z in zip(y,test)))
        assert peak<1e-4
    return dict(sha=digest(dst),max_error=peak,params=sum(p.numel() for p in source.parameters()))

def main(smoke=False):
    torch.set_num_threads(2)
    path=OUT/("dry" if smoke else "model")
    path.mkdir(parents=True,exist_ok=True)
    if (path/"fit.json").exists():raise FileExistsError(path)
    if not smoke:assert spec()==read(OUT/"plan.json")
    d=dataset(smoke)
    first,second,x,y,p1,p2,oof=fit(d,smoke)
    with torch.no_grad():
        a=first(x);b=second(y.flatten(0,1))
        f=choose(a[1]);s=choose(b[1]).view(-1,3)
        r=torch.arange(len(x),device=x.device)
        info=dict(device=torch.cuda.get_device_name(),protocol=spec(),files={},roots=len(r),
                  complete=int(d["ok"].sum()),train=int(d["train"].sum()),smoke=smoke)
        print("shapes",len(x),int(d["ok"].sum()),flush=True)
        keep_keys=["board","side","ok","win","mov1","mov2","risk","regular","score","points","oa","ob"]
        record={k:d[k] for k in keep_keys}
        record.update(oof=oof,first=f,second=s,actual=s[r,f],prior1=p1,prior2=p2.view(len(r),3,6,3,13))
        for k,t in enumerate([a,b]):
            for key,val in zip(("q","adv","cmd","change","sd"),t):
                record[key+str(k+1)]=val.view(len(r),-1,*val.shape[1:]) if k else val
        np.savez_compressed(path/"decisions.npz",**{k:v.cpu().numpy() for k,v in record.items()})
        info["decisions"]=digest(path/"decisions.npz")
        for j,(net,raw,prior) in enumerate(((first,d["x"],p1),(second,d["y"].flatten(0,1),p2))):
            name="first" if j==0 else "second"
            torch.save(net.state_dict(),path/(name+".pt"))
            info["files"][name]=export(net,raw,prior,path/(name+".onnx"))
            info["files"][name]["weights"]=digest(path/(name+".pt"))
        save(path/"fit.json",info)
        print(info)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fit","smoke","freeze"])
    args=p.parse_args()
    if args.mode=="freeze":
        if (OUT/"plan.json").exists():raise FileExistsError(OUT/"plan.json")
        save(OUT/"plan.json",spec())
    else:main(args.mode=="smoke")
