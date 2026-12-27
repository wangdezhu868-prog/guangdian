"""Ordinal distribution over opposing-gate points. Last bin includes all scores >=64.
Squared CDF loss follows https://dlordinal.readthedocs.io/en/stable/_modules/dlordinal/losses/emd_loss.html
"""
import time
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from strategy_v2.stable294_far_data import FOLDER,MODEL,digest,read,save
from strategy_v2.stable294_data import IN
from strategy_v2.lanes_live import session
class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.remember=nn.GRU(58,48,batch_first=True)
        self.prior=nn.GRU(58,32,batch_first=True)
        self.latest=nn.GRU(66,48,batch_first=True)
        self.piece=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,24))
        self.fc=nn.Sequential(nn.Linear(48+32+48+66+17+24*2,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,65))
    def forward(self,x,p,h,past,long):
        mem=self.remember(long)[0][:,-1]
        old=self.prior(past)[0][:,-1]
        obs=self.latest(x)[0][:,-1]
        piece_features=self.piece(p)*p[:,:,13:14]
        z=torch.cat((mem,old,obs,x[:,-1],h,piece_features.sum(1),piece_features.max(1).values),1)
        return self.fc(z).softmax(-1)
def score(y,t):
    pmf=F.one_hot(t,65).float()
    cdf=(y.cumsum(-1)-pmf.cumsum(-1)).square().sum(-1)
    ce=F.nll_loss(y.clamp_min(1.e-7).log(),t,reduction="none")
    bce=F.binary_cross_entropy(y[:,4:].sum(-1).clamp(1.e-6,1.-1.e-6),(t>=4).float(),reduction="none")
    return (cdf+.3*ce+bce).mean()
def run():
    path=FOLDER/"gate.onnx"
    if path.exists():raise FileExistsError(path)
    torch.manual_seed(9650);torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    assert digest(FOLDER/"label.npz")==read(FOLDER/"labels.json")["sha"]
    assert digest(MODEL/"fit.npz")==read(MODEL/"fit.json")["sha"]
    with np.load(MODEL/"fit.npz") as d,np.load(FOLDER/"label.npz") as y:
        board=d["board"]
        x=[torch.as_tensor(d[k],device="cuda") for k in IN]
        truth=torch.as_tensor(y["score"][:,1].clip(0,64),device="cuda").long()
    train=torch.as_tensor(np.flatnonzero(board%5!=0),device="cuda")
    val=torch.as_tensor(np.flatnonzero(board%5==0),device="cuda")
    net=Gate().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    history=[];t0=time.perf_counter()
    def calc(ix):return score(net(*(v[ix] for v in x)),truth[ix])
    for ep in range(12):
        net.train()
        if ep in (7,10):opt.param_groups[0]["lr"]*=.4
        for ix in train[torch.randperm(len(train),device="cuda")].split(512):
            opt.zero_grad(set_to_none=True)
            calc(ix).backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        net.eval()
        with torch.no_grad():loss=float(sum(len(ix)*calc(ix) for ix in val.split(512))/len(val))
        if not np.isfinite(loss):raise ValueError("loss")
        if not history or loss<min(history):best=deepcopy(net.state_dict())
        history.append(loss)
        print(ep+1,loss,round(time.perf_counter()-t0,2),flush=True)
    sec=time.perf_counter()-t0
    net.load_state_dict(best)
    with torch.no_grad():
        inp=[a[val[::131][:96]] for a in x]
        expected=net(*inp).cpu().numpy()
    torch.onnx.export(net.cpu(),tuple(v[:1].cpu() for v in inp),str(path),dynamo=False,opset_version=17,
        input_names=IN,output_names=["points"],dynamic_axes={k:{0:"n"} for k in IN+["points"]})
    ort=session(FOLDER,path.name,{"onnx":digest(path)},"onnx")
    args={k:v.cpu().numpy() for k,v in zip(IN,inp)}
    actual=ort.run(None,args)[0]
    err=float(abs(expected-actual).max())
    assert err<1.e-4
    sample=FOLDER/"sample.npz";np.savez_compressed(sample,**args,points=expected)
    save(FOLDER/"model.json",dict(onnx=digest(path),code=digest(Path(__file__)),sample=digest(sample),label=digest(FOLDER/"labels.json"),
        seconds=sec,error=err,params=sum(v.numel() for v in net.parameters()),gpu=torch.cuda.get_device_name(),
        loss=history,peak=torch.cuda.max_memory_allocated(),best=int(np.argmin(history))+1,
        scope="post-hoc calibration diagnostic. All training and epoch selection used prior nine archives. No policy changes."))
    print(sec,err)
if __name__=="__main__":run()
