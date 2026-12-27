"""Open-source inspirations: hhexiy/opponent (ICML'16), LIAM and DFP.
Joint directions under staying and the actual entry, followed by option-conditional responses.
"""
import copy,time,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
from strategy_v2.relay_protocol import OUT,MODEL,ROOT,save,read,digest
from strategy_v2.relay_rules import WIDTH,LABELS
PLAN=OUT/"fit.json"
SEEDS=[403,881,1387]
EPOCHS=32
KEYS=["x","pair","direction","event","zone","reg","post"]
def plan():
    return dict(protocol=digest(OUT/"protocol.json"),arena=digest(OUT/"arena.json"),
        source={k:digest(ROOT/k) for k in ("relay_data.py","relay_rules.py","relay_net.py","pulse_data.py","pulse_live.py","watch_metric.py")},
        seeds=SEEDS,epochs=EPOCHS,hidden=48,experts=3,features=66+WIDTH,
        split="Standard only. Eligible, fresh on both decision ticks, healthy three leaves and read. Training boards mod 5 != 0. Validation entire standard held boards. No random domain observations or score used in fitting.",
        entry="Initial probe/direct at 102s. Update P(read direction, observed direction) for 105s on 11 consecutive observation prefixes each 0.3s. Identical network on prefix length 1,5 and 11. Recurrent adapter to previous frozen ONNX.",
        second="The last output predicts 3 continuations after 105s, including direction, location zone, intervention effect and regular score changes. Risk and disagreement discount. Selection uses only the observed parent path.",
        performance="Data are fixed interventions, not policy gradients. Evaluate random-only among all external complete eight arms. Compare conservative update and optimistic alternative with selective 102-only. Internal regular separately. No overrule at 111.",
        lookup=list(LABELS),targets=KEYS)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(66,44),nn.SiLU())
        self.intent=nn.Sequential(nn.Linear(WIDTH,32),nn.SiLU())
        self.gru=nn.GRU(76,48,batch_first=True)
        self.pair=nn.Linear(48,25)
        self.router=nn.Linear(48,3)
        self.body=nn.Sequential(nn.Linear(48+44+32+25,96),nn.SiLU(),nn.Dropout(.12))
        self.head=nn.Linear(96,3*(45+6+48+18+3+27))
    def forward(self,x):
        a=self.local(x[:,:,:66])
        b=self.intent(x[:,:,66:])
        mem=self.gru(torch.cat((a,b),-1))[0]
        p=self.pair(mem).softmax(-1)
        last=mem[:,-1]
        weights=self.router(last).softmax(-1)
        hidden=self.body(torch.cat((last,a[:,-1],b[:,-1],p[:,-1]),1))
        r=self.head(hidden).reshape(-1,3,147)
        v=(r*weights.unsqueeze(-1)).sum(1)
        return (p,v[:,:45].reshape(-1,3,3,5).softmax(-1),v[:,45:51].reshape(-1,2,3).sigmoid(),
            v[:,51:99].reshape(-1,2,3,2,4).softmax(-1),v[:,99:117].reshape(-1,2,9).softmax(-1),
            v[:,117:120].sigmoid(),v[:,120:].reshape(-1,3,3,3).softmax(-1),weights)
class Group(nn.Module):
    def __init__(self):
        super().__init__()
        self.models=nn.ModuleList(Net() for _ in SEEDS)
    def forward(self,x):
        z=[torch.stack(t) for t in zip(*(m(x) for m in self.models))]
        a=z[4].reshape(len(self.models),-1,2,3,3)
        gain=(a[:,:,:,:,2]+a[:,:,:,:,1]*.5).sum(-1)-(a[:,:,:,2,:]+a[:,:,:,1,:]*.5).sum(-1)
        sd=((gain-gain.mean(0))**2).mean(0).sqrt()
        out=[v.mean(0) for v in z]
        out[4]=out[4].reshape(-1,2,3,3)
        return (*out,sd)
def ce(p,y):
    return -p.clamp_min(1.e-7).log().gather(-1,y.long().unsqueeze(-1)).mean()
def criterion(model,x,pair,direction,event,zone,reg,post):
    p,d,s,e,w,r,z,m=model(x)
    t=pair[:,None].expand(-1,p.shape[1])
    a=ce(p,t)+.35*ce(p[:,-1],pair)
    hit=(direction[:,1:]!=direction[:,:1]).float()
    b=ce(d,direction)+.6*F.binary_cross_entropy(s,hit)+.4*ce(z,zone)
    c=ce(w,reg[:,:1]*3+reg[:,1:])
    # Mild aggregate load balancing. No rival identities enter routing.
    return .6*a+.8*b+.48*ce(e,event)+1.05*c+.15*F.binary_cross_entropy(r,post)+.03*((m.mean(0)-1./3)**2).sum()
def fit():
    folder=OUT/"standard"
    proof=read(folder/"proof.json")
    assert proof["source"]==digest(ROOT/"relay_data.py") and proof["sample"]==digest(folder/"sample.npz")
    assert read(PLAN)==plan()
    if (MODEL/"trained.json").exists():raise FileExistsError("trained")
    with np.load(folder/"sample.npz",allow_pickle=False) as f:
        sel=f["clean"]
        arrays=[f[k][sel] for k in KEYS]
        ids=f["board"][sel]
    assert len(ids)>500 and np.isin(arrays[-2],[0,1,2]).all()
    assert np.isfinite(arrays[0]).all() and arrays[0].shape[1:]==(11,WIDTH+66)
    torch.set_num_threads(2)
    dataset=[torch.as_tensor(a,device="cuda") for a in arrays]
    train,val=[torch.as_tensor(np.flatnonzero(z),device="cuda") for z in (ids%5!=0,ids%5==0)]
    start=time.monotonic()
    group=Group().cuda()
    runs=[]
    for j,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        m=Net().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.01)
        curve=[]
        for ep in range(EPOCHS):
            m.train()
            for ix in train[torch.randperm(len(train),device="cuda")].split(128):
                opt.zero_grad(set_to_none=True)
                q=criterion(m,*[v[ix] for v in dataset])
                q.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
            m.eval()
            with torch.no_grad():
                cost=sum(len(ix)*float(criterion(m,*[v[ix] for v in dataset])) for ix in val.split(192))/len(val)
            if not curve or cost<min(curve):group.models[j].load_state_dict(m.state_dict())
            curve.append(cost)
        runs.append(dict(selected=int(np.argmin(curve))+1,validation=curve))
        print("fit",seed,min(curve),round(time.monotonic()-start,2),flush=True)
    group.eval()
    weight=MODEL/"relay.pt"
    torch.save(group.state_dict(),weight)
    with torch.no_grad():
        x=dataset[0][val[:48]]
        ref={k:z.detach().cpu().numpy() for k,z in zip(LABELS,group(x))}
        ref["x"]=x.cpu().numpy()
        for n in (1,5):ref["p"+str(n)]=group(x[:,:n])[0].cpu().numpy()
    file=MODEL/"relay.onnx"
    torch.onnx.export(group.cpu(),(x[:1].cpu(),),str(file),opset_version=17,dynamo=False,
        input_names=["x"],output_names=list(LABELS),
        dynamic_axes={"x":{0:"n",1:"t"},**{k:({0:"n",1:"t"} if k=="pair" else {0:"n"}) for k in LABELS}})
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    model=ort.InferenceSession(str(file),providers=["CPUExecutionProvider"],sess_options=opt)
    pred=model.run(list(LABELS),{"x":ref["x"]})
    err={k:float(abs(ref[k]-v).max()) for k,v in zip(LABELS,pred)}
    for n in (1,5):
        prefix=model.run(["pair"],{"x":ref["x"][:,:n]})[0]
        err["prefix"+str(n)]=float(max(abs(prefix-ref["p"+str(n)]).max(),abs(prefix-ref["pair"][:,:n]).max()))
    assert max(err.values())<.0005,err
    np.savez_compressed(MODEL/"fixture.npz",**ref)
    result=dict(plan=digest(PLAN),source=proof,boards=np.unique(ids).tolist(),train=len(train),validation=len(val),runs=runs,
           parameters=sum(q.numel() for q in group.parameters()),gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
           errors=err,onnx=digest(file),weights=digest(weight),fixture=digest(MODEL/"fixture.npz"))
    save(MODEL/"trained.json",result)
    print(result["parameters"],max(err.values()),result["seconds"])
if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        if PLAN.exists():raise FileExistsError()
        save(PLAN,plan())
    elif sys.argv[1:]==["fit"]:fit()
    else:raise ValueError()
