"""Causal histories, joint regulation outcomes and paired changes in opponent behavior."""
import sys,time,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
from strategy_v2.pulse_data import (OUT,MODEL,ROOT,GROUPS,digest,read,save,training,directions,events)
PLAN=OUT/"fit_plan.json"
SEEDS=(467,177,619)
EPOCHS=19
NAMES=["state","paired","behavior","shift","route","contact","uncertainty"]
def design():
    return dict(sources={k:digest(ROOT/("pulse_"+k+".py")) for k in ("net","data","forest","rule")},
          groups={k:digest(ROOT/"results"/k/"manifest.json") for k in GROUPS},members=list(SEEDS),epochs=EPOCHS,
          forest=digest(MODEL/"trees.json"),split="previous Mini external first three alternatives valid, board % 5 == 0 validation",
          conditional="First branch is unmodified read to terminal. Other two interventions occur at 102s. Paired joint labels use regulation only.",
          early="At 78s network is trained on current status where recorded and future decisions at 102s, never on unobserved earlier treatment outcomes.",
          prefix=[131,171],features="local 58 x 0.6s only. No identity, board, true score, future commands, position truth or terminal result inputs.",
          labels=NAMES,horizon=[1.2,3.,6.],classes=["loss","draw","win"],directions=["stop","return","attack","up","down"],
          event_classes=["neither","only alternative","only read","both"])
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(58,56),nn.SiLU())
        self.memory=nn.GRU(56,64,batch_first=True)
        self.score=nn.Linear(64,3)
        self.body=nn.Sequential(nn.Linear(64+58,128),nn.SiLU(),nn.Dropout(.1),nn.Linear(128,96),nn.SiLU())
        self.out=nn.Linear(96,18+45+6+48+3)
    def forward(self,x):
        h=self.memory(self.enc(x))[0]
        state=self.score(h)
        def head(j):
            v=self.out(self.body(torch.cat((h[:,j],x[:,j]),1)))
            return (v[:,:18].reshape(-1,2,9),v[:,18:63].reshape(-1,3,3,5),v[:,63:69].reshape(-1,2,3),
                  v[:,69:117].reshape(-1,2,3,2,4),v[:,117:])
        if self.training or self.learning:return state,head(130),head(-1)
        a,b,c,d,e=head(-1)
        return (state[:,-1].softmax(-1),a.softmax(-1).reshape(-1,2,3,3),
              b.softmax(-1),c.sigmoid(),d.softmax(-1),e.sigmoid())
    learning=False
class Trio(nn.Module):
    def __init__(self):
        super().__init__()
        self.members=nn.ModuleList(Net() for _ in SEEDS)
    def forward(self,x):
        pred=[torch.stack(z) for z in zip(*(n(x) for n in self.members))]
        joint=pred[1]
        delta=(joint[:,:,:,:,2]+joint[:,:,:,:,1]*.5).sum(-1)-(joint[:,:,:,2,:]+joint[:,:,:,1,:]*.5).sum(-1)
        sigma=((delta-delta.mean(0))**2).mean(0).sqrt()
        return tuple(v.mean(0) for v in pred)+(sigma,)
def ce(a,y):
    return F.cross_entropy(a.reshape(-1,a.shape[-1]),y.reshape(-1).long(),reduction="none").reshape(len(a),-1)
def loss(m,x,truth,known,guard,y,direction,event,flag):
    s,h,f=m(x)
    p,b,c,d,e=f
    lp=ce(s,truth)
    weight=1.+guard.float()
    target=y[:,:1]*3+y[:,1:]
    status=(lp*known).sum()/known.sum()+.5*lp[:,-1].mean()
    main=ce(p,target).mean(1)+.26*ce(h[0],target).mean(1)
    shift=(direction[:,1:]!=direction[:,:1]).float()
    loco=ce(b,direction).mean()+.5*F.binary_cross_entropy_with_logits(c,shift)+.7*ce(d,event).mean()
    score=F.binary_cross_entropy_with_logits(e,flag.float())
    return status*.9+(main*weight).mean()/weight.mean()+.62*loco+.26*score
def options():
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return opts
def infer(x):
    info=read(MODEL/"main.json")
    p=MODEL/"pulse.onnx"
    assert digest(p)==info["onnx"]
    net=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"],sess_options=options())
    return tuple(np.concatenate(z) for z in zip(*(net.run(NAMES,{"x":x[i:i+96]}) for i in range(0,len(x),96))))
def fit():
    assert read(PLAN)==design()
    if (MODEL/"main.json").exists():raise FileExistsError()
    t=time.monotonic()
    torch.set_num_threads(2)
    d,tr=training()
    dataset=(d["x"],d["status"],d["known"],d["guard"],d["outcome"],directions(d["motion"]),
             events(d["position"],d["path"]),d["flags"])
    data=[torch.as_tensor(a,device="cuda") for a in dataset]
    net=Trio().cuda()
    train,test=[torch.as_tensor(np.flatnonzero(k),device="cuda") for k in (tr,~tr)]
    report=dict(plan=digest(PLAN),gpu=torch.cuda.get_device_name(),train=len(train),val=len(test),
        fits=[],boards=np.unique(d["board"]).tolist(),seconds=0)
    for i,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        one=Net().cuda()
        one.learning=True
        opt=torch.optim.AdamW(one.parameters(),lr=.003,weight_decay=.008)
        curve=[]
        for ep in range(EPOCHS):
            one.train()
            for ix in train[torch.randperm(len(train),device="cuda")].split(144):
                opt.zero_grad(set_to_none=True)
                value=loss(one,*[k[ix] for k in data])
                value.backward()
                nn.utils.clip_grad_norm_(one.parameters(),1.)
                opt.step()
            one.eval()
            with torch.no_grad():
                q=sum(len(ix)*float(loss(one,*[k[ix] for k in data])) for ix in test.split(192))/len(test)
            if not curve or q<min(curve):net.members[i].load_state_dict(one.state_dict())
            curve.append(q)
        report["fits"].append(dict(selected=int(np.argmin(curve))+1,loss=curve))
        print("trained",seed,min(curve),round(time.monotonic()-t,2),flush=True)
    net.eval()
    torch.save(net.state_dict(),MODEL/"pulse.pt")
    info={}
    with torch.no_grad():
        for j in (131,171):
            x=data[0][test[:64],:j]
            for k,z in zip(NAMES,net(x)):info[k+str(j)]=z.cpu().numpy()
    info["x"]=x.cpu().numpy()
    np.savez_compressed(MODEL/"sample.npz",**info)
    path=MODEL/"pulse.onnx"
    torch.onnx.export(net.cpu(),(x[:1].cpu(),),str(path),opset_version=17,dynamo=False,input_names=["x"],output_names=NAMES,
           dynamic_axes={"x":{0:"n",1:"steps"},**{k:{0:"n"} for k in NAMES}})
    runner=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"],sess_options=options())
    errors=[]
    for j in (131,171):
        pred=runner.run(NAMES,{"x":info["x"][:,:j]})
        errors.append(max(float(abs(info[k+str(j)]-z).max()) for k,z in zip(NAMES,pred)))
    assert max(errors)<.001,errors
    report.update(seconds=time.monotonic()-t,export=errors,onnx=digest(path),weights=digest(MODEL/"pulse.pt"),
            sample=digest(MODEL/"sample.npz"),params=sum(v.numel() for v in net.parameters()))
    save(MODEL/"main.json",report)
    print(report["params"],errors,report["seconds"])
if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        if PLAN.exists():raise FileExistsError()
        save(PLAN,design())
    elif sys.argv[1:]==["fit"]:fit()
    else:raise ValueError()
