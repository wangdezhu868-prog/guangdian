"""CUDA training. Observed tracks as a Deep Set, local GRU history and action-conditional measurements.
References: Zaheer et al. 2017, Papoudakis et al. 2021 (LIAM), Dosovitskiy & Koltun 2017 (DFP).
"""
import sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
from strategy_v2.reserve_protocol import ROOT,OUT,MODEL,LOCK,digest,save,read
from strategy_v2.reserve_inputs import KEYS
from strategy_v2.lanes_live import session
SEEDS=[607,937,1471]
EPOCHS=26
SPEC=OUT/"design.json"
INPUTS=["x","p","h"]
NAMES=INPUTS+["pair","returns","risk","score","mask"]
def plan():
    return dict(run=digest(LOCK),file={k:digest(ROOT/k) for k in ("reserve_inputs.py","reserve_net.py","reserve_data.py")},
        seeds=SEEDS,epochs=EPOCHS,split="Only random fit. Board mod 5 == 0 held for early stop. Mask stale. All sides, roles and times grouped.",
        raw="11x58 historical rows and 8 deltas, 32 observed chess tracks (14 features), 10 stages and 2 past interventions, 1 time flag.",
        targets="3 first alternatives x 3 horizons x paired 25 directions. By plan: change in regulation utility, occurrence of new warning, lost and gained score of each side between choice and static settlement / 10.",
        routing="Direct prediction of nine joint 105/111 schedules. After actual second move, reassess with 111 measurements. Crop last output to 3 options.",
        cost="Paired gain minus 0.4 SD, 0.15 excess warning probability, 0.08 excess own lost value and 0.04 additional other gain in 10-point units. Require >0.025.",
        measure="Score static after stopping. Comparator regular win=1 draw=0.5 loss=0. Shared rerun of gold only used for held-out leaderboard.")

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,28),nn.SiLU())
        self.obs=nn.Sequential(nn.Linear(66,48),nn.SiLU())
        self.hist=nn.GRU(48,64,batch_first=True)
        self.scene=nn.Sequential(nn.Linear(64+48+56+17,120),nn.SiLU(),nn.Dropout(.10))
        self.response=nn.Linear(120,3*3*25)
        self.value=nn.Sequential(nn.Linear(120+3*3*5+9,128),nn.SiLU(),nn.Dropout(.08),nn.Linear(128,12*10))
    def forward(self,x,p,h):
        # Last channel masks invalid slots even if a tracker has retained previous geometry.
        piece_features=self.phi(p)*p[:,:,13:]
        local=self.obs(x)
        hist=self.hist(local)[0][:,-1]
        pooled=torch.cat((piece_features.sum(1)/6.,piece_features.amax(1)),1)
        scene=self.scene(torch.cat((hist,local[:,-1],pooled,h),1))
        pair=self.response(scene).reshape(-1,3,3,25).softmax(-1)
        influence=(1-pair[:,:,:,::6].sum(-1)).clamp(0.,1.)
        future=pair.reshape(-1,3,3,5,5).sum(-2)
        logits=self.value(torch.cat((scene,future.flatten(1),influence.flatten(1)),1)).reshape(-1,12,10)
        plan=torch.where(h[:,None,-1:]>.5,torch.cat([logits[:,9:],logits[:,3:9]],1),logits[:,:9])
        return (pair,influence,plan[:,:,:5].softmax(-1),plan[:,:,5].sigmoid(),F.softplus(plan[:,:,6:]))

class Group(nn.Module):
    def __init__(self):
        super().__init__()
        self.models=nn.ModuleList(Policy() for _ in SEEDS)
    def forward(self,x,p,h):
        z=[torch.stack(v) for v in zip(*(m(x,p,h) for m in self.models))]
        gain=z[2][...,4]-z[2][...,0]+.5*(z[2][...,3]-z[2][...,1])
        sd=((gain-gain.mean(0))**2).mean(0).sqrt()
        return (*(q.mean(0) for q in z),sd)

def loss(net,x,p,h,pair,returns,risk,score,mask):
    y,prob,reg,warn,sv=net(x,p,h)
    def ce(q,u):return -q.clamp_min(1.e-7).log().gather(-1,u.long().unsqueeze(-1)).squeeze(-1)
    def mean(q):return (q*mask).sum()/mask.sum()
    # First-column labels compare continuing against itself, with zero prescribed effect.
    act=ce(y,pair).mean()
    alter=F.binary_cross_entropy(prob,((pair//5)!=(pair%5)).float())
    regret=mean(ce(reg,returns))
    riskloss=mean(F.binary_cross_entropy(warn,risk,reduction="none"))
    chess=mean(F.smooth_l1_loss(sv,score*.1,reduction="none",beta=.2).mean(-1))
    return .62*act+.26*alter+1.7*regret+.25*riskloss+1.8*chess

def examples():
    meta=read(OUT/"data.json")
    assert meta["source"]==digest(ROOT/"reserve_data.py")
    arrays=[]
    for i,file in enumerate(["mid","late"]):
        p=OUT/"fit"/(file+".npz")
        assert digest(p)==meta["files"][i]["sha"]
        with np.load(p,allow_pickle=False) as f:
            use=f["clean"]
            data={k:f[k][use] for k in NAMES[:-1]+["board"]}
        labels=data["returns"]
        assert np.isin(labels,np.arange(5)).all()
        data["mask"]=np.ones_like(labels,dtype="f")
        if i:
            for k in ("returns","risk","score","mask"):
                t=data[k]
                data[k]=np.concatenate([t,np.zeros((len(t),6,*t.shape[2:]),dtype=t.dtype)],1)
        arrays.append(data)
    return {k:np.concatenate([z[k] for z in arrays]) for k in arrays[0]}

def train():
    assert read(SPEC)==plan()
    dst=MODEL/"trained.json"
    if dst.exists():raise FileExistsError(dst)
    examples_=examples()
    boards=examples_["board"]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dataset=[torch.as_tensor(examples_[k],device="cuda") for k in NAMES]
    train,val=[torch.as_tensor(np.flatnonzero(g),device="cuda") for g in (boards%5!=0,boards%5==0)]
    assert len(train)>2500 and len(val)>500
    t0=time.monotonic()
    group=Group().cuda()
    runs=[]
    for j,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        net=Policy().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=.01)
        curve=[]
        for ep in range(EPOCHS):
            net.train()
            for ix in train[torch.randperm(len(train),device="cuda")].split(192):
                opt.zero_grad(set_to_none=True)
                q=loss(net,*[v[ix] for v in dataset])
                q.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            with torch.no_grad():
                validation=sum(len(ix)*float(loss(net,*[v[ix] for v in dataset])) for ix in val.split(256))/len(val)
            if not curve or validation<min(curve):group.models[j].load_state_dict(net.state_dict())
            curve.append(validation)
        runs.append(dict(epoch=1+int(np.argmin(curve)),validation=curve))
        print("fit",seed,min(curve),round(time.monotonic()-t0,2),flush=True)
    group.eval()
    torch.save(group.state_dict(),MODEL/"reserve.pt")
    with torch.no_grad():
        ix=torch.cat([val[:32],val[-32:]])
        x=tuple(v[ix] for v in dataset[:3])
        ref={k:a.cpu().numpy() for k,a in zip(INPUTS,x)}
        ref.update({k:z.cpu().numpy() for k,z in zip(KEYS,group(*x))})
    file=MODEL/"reserve.onnx"
    torch.onnx.export(group.cpu(),tuple(a[:1].cpu() for a in x),str(file),opset_version=17,dynamo=False,
        input_names=INPUTS,output_names=list(KEYS),dynamic_axes={k:{0:"n"} for k in INPUTS+list(KEYS)})
    model=session(MODEL,file.name,{"onnx":digest(file)},"onnx")
    err={}
    for n in (1,64):
        y=model.run(list(KEYS),{k:ref[k][:n] for k in INPUTS})
        for k,z in zip(KEYS,y):err[k+str(n)]=float(abs(ref[k][:n]-z).max())
    assert max(err.values())<.0005,err
    np.savez_compressed(MODEL/"fixture.npz",**ref)
    record=dict(source=digest(SPEC),data=digest(OUT/"data.json"),boards=np.unique(boards).tolist(),
       sizes=dict(train=len(train),val=len(val),early=int((examples_["h"][:,-1]==0).sum())),
       seconds=time.monotonic()-t0,gpu=torch.cuda.get_device_name(),parameters=sum(q.numel() for q in group.parameters()),
       runs=runs,errors=err,weights=digest(MODEL/"reserve.pt"),onnx=digest(file),fixture=digest(MODEL/"fixture.npz"))
    save(dst,record)
    print(record["sizes"],record["parameters"],max(err.values()),record["seconds"])
if __name__=="__main__":
    if sys.argv[1]=="freeze":
        if SPEC.exists():raise FileExistsError(SPEC)
        save(SPEC,plan())
    elif sys.argv[1]=="fit":train()
    else:raise ValueError()
