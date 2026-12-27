"""Disentangle an intervention-only response from an opponent who would do it anyway.
The four mutually exclusive labels come from actual paired branches in the simulator.
"""
from pathlib import Path
import sys,time
import torch
from torch import nn
import numpy as np
import onnxruntime as ort
from strategy_v2.watch_collect import OUT,ROOT,digest,read,save
from strategy_v2.watch_data import load_train
from strategy_v2.watch_net import options
from strategy_v2.watch_metric import auc,categorical

DST=OUT/"effect"
def labels(d):
    # Geometry reused from mind_net.labels for all three horizons.
    loc=d["trajectory"][:,:,:3,:2]
    dx,dy=np.moveaxis(loc-d["base"][:,None,None,:2],-1,0)
    back=(dx>.37)&(loc[:,:,:,0]>1.36)
    leave=((loc[:,:,:,0]<2.18)|(abs(loc[:,:,:,1])>.38))&((dx<-.26)|(abs(dy)>.25))
    e=np.stack((back,leave),-1).astype(np.int64)
    return e[:,:1]*2+e[:,1:4]
class Paired(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=nn.Sequential(nn.Linear(58,48),nn.LayerNorm(48),nn.SiLU())
        self.rnn=nn.GRU(48,48,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,80),nn.SiLU(),nn.Dropout(.12),nn.Linear(80,48))
    def forward(self,x):
        # Last 12s of available observations. No position from the referee is an input.
        encoded=self.frame(x[:,-21:])
        h=self.rnn(encoded)[0][:,-1]
        return self.head(torch.cat([h,encoded[:,-1]],1)).reshape(-1,2,3,2,4)

class Committee(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets=nn.ModuleList(Paired() for _ in range(3))
    def forward(self,x):
        return torch.stack([net(x).softmax(-1) for net in self.nets]).mean(0)

def fit():
    DST.mkdir(exist_ok=True,parents=True)
    if (DST/"fit.json").exists():raise FileExistsError(DST)
    t0=time.monotonic()
    torch.set_num_threads(1)
    d,train,val=load_train()
    x=torch.as_tensor(d["x"],device="cuda")
    y=labels(d)[:,:2]
    y0=torch.as_tensor(y,device="cuda")
    tr,va=[torch.as_tensor(np.flatnonzero(k),device="cuda") for k in (train,val)]
    seeds=[4891,6032,8177]
    model=Committee().cuda()
    def loss(net,idx):return nn.functional.cross_entropy(net(x[idx]).flatten(0,-2),y0[idx].flatten())
    specs=dict(seed=seeds,train=len(tr),validation=len(va),device=torch.cuda.get_device_name(),script=digest(Path(__file__)),
               inputs={k:digest(OUT/k/"manifest.json") for k in ("train","random")},
               actions=["probe","direct"],time=[1.2,3.,6.],events=["retreat","leave"],classes=["neither","only_action","only_read","both"],
               selected=[],prior=np.eye(4,dtype=float)[y[train]].mean(0).tolist())
    for i,seed in enumerate(seeds):
        torch.manual_seed(seed)
        m=Paired().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.002)
        best=100.
        for epoch in range(26):
            m.train()
            for idx in tr[torch.randperm(len(tr),device=tr.device)].split(96):
                opt.zero_grad(set_to_none=True)
                ll=loss(m,idx)
                ll.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
            m.eval()
            with torch.no_grad():stat=float(loss(m,va))
            if stat<best:
                best=stat
                choice=epoch+1
                model.nets[i].load_state_dict(m.state_dict())
        specs["selected"].append(choice)
    model.eval()
    with torch.no_grad():reference=model(x[va]).cpu().numpy()
    inputs=x[va].cpu()
    torch.save(model.state_dict(),DST/"effect.pt")
    p=DST/"effect.onnx"
    torch.onnx.export(model.cpu(),(inputs[:1],),str(p),dynamo=False,opset_version=17,
        input_names=["x"],output_names=["events"],dynamic_axes={"x":{0:"batch"},"events":{0:"batch"}})
    onnx=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"],sess_options=options())
    pred=onnx.run(["events"],{"x":inputs.numpy()})[0]
    err=float(np.max(abs(pred-reference)))
    assert err<1e-4
    specs.update(onnx=digest(p),error=err,params=sum(p.numel() for p in model.parameters()),
                 validation_ce=float(-np.log(np.take_along_axis(pred,y[val,...,None],axis=-1).clip(1.e-7)).mean()),
                 seconds=time.monotonic()-t0)
    save(DST/"fit.json",specs)
    print(specs["selected"],err,specs["seconds"])

def evaluate(d):
    spec=read(DST/"fit.json")
    assert spec["script"]==digest(Path(__file__)) and digest(DST/"effect.onnx")==spec["onnx"]
    s=ort.InferenceSession(str(DST/"effect.onnx"),providers=["CPUExecutionProvider"],sess_options=options())
    q=np.concatenate([s.run(["events"],{"x":v})[0] for v in np.array_split(d["x"],24)])
    y=labels(d)
    ok=(d["role"]<8)&d["valid"][:,:4].all(1)
    out=dict(n=int(ok.sum()),valid_checksum=digest(OUT/"audit.json"),model=digest(DST/"fit.json"),
          primary="Exploratory held-out diagnosis only. Calibration and rates for the intervention-only event among all usable external board pairs. First three arms are read, probe, direct.")
    for tag,key,typ in [("recall",3,0),("draw",2,1)]:
        out[tag]={}
        for label,scope in [("all",ok),("applicable",ok&(d["option"][:,1]==key)),("triggered",ok&(d["option"][:,1]==key)&d["eligible"])]:
            mask=np.flatnonzero(scope)
            rep=[]
            if not len(mask):continue
            for h in range(3):
                p=q[mask,0,h,typ]
                truth=y[mask,0,h,typ];cb=y[mask,2,h,typ]
                changed=truth==1
                prior=spec["prior"][0][h][typ][1]
                delta=d["win"][mask,1].astype(int)-d["win"][mask,0].astype(int)
                u=p[:,1]
                rank=u.argsort(kind="stable")
                def group(ids):
                    return dict(n=len(ids),events=int(changed[ids].sum()),extra_wins=int(delta[ids].sum()))
                rep.append(dict(n=len(mask),counts=np.bincount(truth,minlength=4).tolist(),
                         repeat_only=int((cb==1).sum()),event_brier=float(np.mean((u-changed)**2)),
                         prior_brier=float(np.mean((prior-changed)**2)),auc=auc(u,changed),
                         all_classes=categorical(p,truth),probability=float(u.mean()),prior=prior,
                         during=group(np.flatnonzero(changed)),outside=group(np.flatnonzero(~changed)),
                         highest_quarter=group(rank[-max(1,len(rank)//4):]),rest=group(rank[:-max(1,len(rank)//4)])))
            out[tag][label]=rep
    save(DST/"audit.json",out)
    np.savez_compressed(DST/"estimates.npz",p=q,y=y)
    return out
if __name__=="__main__":
    if sys.argv[1]=="fit":fit()
    elif sys.argv[1]=="audit":
        from strategy_v2.watch_report import check,join
        d=join(*[check(k)[0] for k in ("verify","dr")])
        print(evaluate(d)["n"])
    else:raise ValueError()
