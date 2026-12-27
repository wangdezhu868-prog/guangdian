"""Continuous read-policy prediction under partial observations. Supervised on frozen Mini prefixes."""
import sys,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
from strategy_v2.lanes_net import OUT,MODEL,SPLITS,training,digest,PREV,options,read,save
N=40
STEPS=(1,2,5)
PLAN=OUT/"scout_plan.json"
def plan():
    return dict(code=digest(Path(__file__)),parent=digest(OUT/"fit.json"),
       training={k:digest(PREV/k/"manifest.json") for k in SPLITS},seed=1983,epochs=14,hidden=N,
       target="Next local rival positions at +0.6, +1.2, +3.0 seconds and max-axis gap <450mm at any of five future samples. Prefixes of read policy; no intervention.",
       split="board %5 == 0 validation on older datasets. Blind: lanes fast and var, no future telemetry supplied.")
def label(x):
    me=x[:,:,:2]*np.array([3.,1.],np.float32)
    other=x[:,:,2:4]*np.array([3.,1.],np.float32)
    ok=x[:,:,6]>.5
    ok=np.logical_and.reduce([ok[:,k:k+166] for k in range(6)])
    gap=abs(me-other).max(-1)
    near=np.minimum.reduce([gap[:,k:k+166] for k in range(1,6)])<.45
    future=np.stack([other[:,k:k+166] for k in STEPS],2)
    return future,near.astype(np.float32),ok
class Online(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(58,40),nn.SiLU())
        self.mem=nn.GRU(40,N,batch_first=True)
        self.out=nn.Sequential(nn.Linear(40+N,64),nn.SiLU(),nn.Linear(64,7))
        self.register_buffer("scale",torch.tensor([3.,1.]))
    def forward(self,x,h):
        f=self.enc(x)
        r,b=self.mem(f,h)
        y=self.out(torch.cat((r,f),-1))
        loc=x[:,:,None,2:4]*self.scale+y[:,:,:6].reshape(x.shape[0],x.shape[1],3,2)
        return torch.stack((loc[...,0].clamp(.147,2.853),loc[...,1].clamp(-.853,.853)),-1),y[:,:,6].sigmoid(),b

def loss(net,x,truth,y,mask):
    p,q,_=net(x,torch.zeros((1,len(x),N)))
    error=F.smooth_l1_loss(p,truth,beta=.15,reduction="none").mean((2,3))
    risk=F.binary_cross_entropy(q,y,reduction="none")
    return ((error+.16*risk)*mask).sum()/mask.sum().clamp_min(1.)
def run():
    assert read(PLAN)==plan()
    if (MODEL/"scout.json").exists():raise FileExistsError()
    torch.set_num_threads(2)
    torch.manual_seed(1983)
    d=training()
    x=d["x"]
    data=[torch.from_numpy(v) for v in (x[:,:166],*label(x))]
    split=d["board"]%5!=0
    train,val=map(torch.from_numpy,(np.flatnonzero(split),np.flatnonzero(~split)))
    net=Online()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    start=time.monotonic()
    curve=[]
    for ep in range(14):
        net.train()
        for rows in train[torch.randperm(len(train))].split(96):
            opt.zero_grad(set_to_none=True)
            a=loss(net,*[v[rows] for v in data])
            a.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():s=sum(len(ix)*float(loss(net,*[v[ix] for v in data])) for ix in val.split(128))/len(val)
        if not curve or s<min(curve):best=copy.deepcopy(net.state_dict())
        curve.append(s)
        print(ep+1,s,round(time.monotonic()-start,2),flush=True)
    net.load_state_dict(best)
    net.eval()
    path=MODEL/"scout.onnx"
    a,h=torch.from_numpy(x[:1,:1]),torch.zeros((1,1,N))
    torch.onnx.export(net,(a,h),str(path),dynamo=False,opset_version=17,input_names=["x","h"],
       output_names=["xy","near","hidden"],dynamic_axes={"x":{0:"n",1:"t"},"h":{1:"n"},"xy":{0:"n",1:"t"},"near":{0:"n",1:"t"},"hidden":{1:"n"}})
    runner=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"],sess_options=options())
    z=x[val.numpy()[:16]]
    init=np.zeros((1,len(z),N),np.float32)
    p,q,_=runner.run(None,dict(x=z,h=init))
    with torch.no_grad():a,b,_=net(torch.from_numpy(z),torch.from_numpy(init))
    err=max(float(abs(p-a.numpy()).max()),float(abs(q-b.numpy()).max()))
    each=[]
    for i in range(z.shape[1]):
        m,u,init=runner.run(None,dict(x=z[:,i:i+1],h=init))
        each.append(max(float(abs(p[:,i]-m[:,0]).max()),float(abs(q[:,i]-u[:,0]).max())))
    assert max(err,max(each))<.0002
    save(MODEL/"scout.json",dict(onnx=digest(path),plan=digest(PLAN),training=len(train),validation=len(val),
        points=int(data[-1][train].sum()),valid_points=int(data[-1][val].sum()),curve=curve,selected=int(np.argmin(curve))+1,
        err=err,step_err=max(each),params=sum(k.numel() for k in net.parameters()),seconds=time.monotonic()-start))
if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        if PLAN.exists():raise FileExistsError(PLAN)
        save(PLAN,plan())
    elif sys.argv[1:]==["fit"]:run()
    else:raise ValueError()
