"""Paired gate-score posteriors at t=105, using the stable294 ordinal loss on both endpoints.
Only historical local observations enter the forward pass. Archived labels are used solely for offline training.
"""
import copy,sys,time
from pathlib import Path
import numpy as np
from strategy_v2.stable294_data import ROOT,MODEL,IN,history,digest,read,save
from strategy_v2.stable294_far_data import FOLDER as GATE
from strategy_v2.lanes_live import session
OUT=ROOT/"results/bank294"
LOCK=OUT/"design.json"
def spec():
    return dict(code=digest(Path(__file__)),decision=digest(ROOT/"bank294_eval.py"),
        encoder=digest(ROOT/"stable294_far_net.py"),source=digest(MODEL/"fit.json"),
        labels=digest(GATE/"labels.json"),fit_cohorts=[2300,2301,2302,2410,2411,2520,2521],
        seed=7251,epochs=16,where="105 s only. 7 original cohorts. Hold board mod 5 == 0.",
        aim="Exploratory re-use. Local-history and last-frame ablation. Two ordinal distributions; compare median and 4-point errors on eligible home decisions. Train same downstream trees on reply294 + stable294; report on fuse294; this is not a new holdout.")
def data():
    assert digest(MODEL/"fit.npz")==read(MODEL/"fit.json")["sha"]
    assert digest(GATE/"label.npz")==read(GATE/"labels.json")["sha"]
    with np.load(MODEL/"fit.npz") as d:
        b=d["board"]
        want=(d["h"][:,-1]==0)&np.isin(b//10000,spec()["fit_cohorts"])
        src={k:d[k][want] for k in IN}
    with np.load(GATE/"label.npz") as f:src["score"]=f["score"][want]
    src["board"]=b[want]
    assert len(np.unique(src["board"]//10000))==7 and src["score"].min()>=0
    np.savez_compressed(OUT/"train.npz",**src)
    print("eligible",len(src["board"]))
def train(mode):
    import torch
    from torch import nn
    from strategy_v2.stable294_far_net import Gate,score
    class Twin(Gate):
        def __init__(self):
            super().__init__()
            self.fc[-1]=nn.Linear(128,130)
        def forward(self,x,p,h,past,long):
            # Keep the last-frame baseline's input signature identical. No observations after t=105.
            if mode=="last":
                long=long*0.
                past=past*0.
                x=torch.cat((x[:,:-1]*0.,torch.cat((x[:,-1:,:58],x[:,-1:,58:]*0.),-1)),1)
            mem=self.remember(long)[0][:,-1]
            old=self.prior(past)[0][:,-1]
            obs=self.latest(x)[0][:,-1]
            piece_features=self.piece(p)*p[:,:,13:14]
            z=torch.cat((mem,old,obs,x[:,-1],h,piece_features.sum(1),piece_features.max(1).values),1)
            return self.fc(z).reshape(-1,2,65).softmax(-1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(spec()["seed"])
    torch.cuda.set_per_process_memory_fraction(.13)
    dest=OUT/(mode+".onnx")
    if dest.exists():raise FileExistsError(dest)
    with np.load(OUT/"train.npz") as d:
        val=d["board"]%5==0
        tr,va=[torch.as_tensor(np.flatnonzero(v),device="cuda") for v in (~val,val)]
        x=[torch.as_tensor(d[k],device="cuda") for k in IN]
        y=torch.as_tensor(d["score"].clip(0,64),device="cuda").long()
    net=Twin().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0024,weight_decay=.012)
    def objective(ix):
        p=net(*(v[ix] for v in x))
        return score(p.reshape(-1,65),y[ix].flatten())
    start=time.monotonic();loss=[]
    for epoch in range(spec()["epochs"]):
        net.train()
        for ix in tr[torch.randperm(len(tr),device="cuda")].split(512):
            opt.zero_grad(set_to_none=True)
            z=objective(ix)
            z.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():v=sum(len(ix)*float(objective(ix)) for ix in va.split(512))/len(va)
        if not np.isfinite(v):raise ValueError("loss")
        if not loss or v<min(loss):best=copy.deepcopy(net.state_dict())
        loss.append(v)
    net.load_state_dict(best)
    obs=[t[va[:64]] for t in x]
    with torch.no_grad():truth=net(*obs).cpu().numpy()
    torch.onnx.export(net.cpu(),tuple(v[:1].cpu() for v in obs),str(dest),dynamo=False,opset_version=17,
        input_names=IN,output_names=["points"],dynamic_axes={k:{0:"n"} for k in IN+["points"]})
    meta=dict(onnx=digest(dest),plan=digest(LOCK),train=len(tr),validation=len(va),
        epoch=1+int(np.argmin(loss)),loss=loss,device=torch.cuda.get_device_name(),seconds=time.monotonic()-start)
    s=session(OUT,dest.name,meta,"onnx")
    errors=[]
    for n in (1,64):
        out=s.run(None,{k:a[:n].cpu().numpy() for k,a in zip(IN,obs)})[0]
        errors.append(float(np.max(abs(out-truth[:n]))))
    assert max(errors)<.0003
    meta["errors"]=errors
    save(OUT/(mode+".json"),meta)
    print(mode,min(loss),errors,meta["seconds"],flush=True)
def interpret(p):
    return np.column_stack([(p.cumsum(-1)>=.5).argmax(-1),p[:,:,4:].sum(-1),p@np.arange(65)]).astype("f")
class Scores:
    def __init__(self,mode="memory"):
        if mode not in ("memory","last"):raise ValueError(mode)
        meta=read(OUT/(mode+".json"))
        if meta["plan"]!=digest(LOCK):raise ValueError("model mismatch")
        self.s=session(OUT,mode+".onnx",meta,"onnx")
    def predict(self,arg):
        n=len(arg["x"])
        if not n or np.any(arg["h"][:,-1]):raise ValueError("105 s only")
        if any(arg[k].dtype!=np.float32 or not np.isfinite(arg[k]).all() for k in IN):raise ValueError("inputs")
        p=np.vstack([self.s.run(None,{k:arg[k][i] for k in IN})[0] for i in np.array_split(np.arange(n),1+n//160)])
        if p.shape!=(n,2,65) or p.min()<0 or not np.isfinite(p).all() or not np.allclose(p.sum(-1),1.,atol=1.e-5):
            raise ValueError("scores")
        return p
if __name__=="__main__":
    if sys.argv[1]=="lock":
        OUT.mkdir(exist_ok=True)
        if LOCK.exists():raise FileExistsError(LOCK)
        save(LOCK,spec());data()
    elif sys.argv[1]=="fit":
        assert read(LOCK)==spec()
        for mode in ("memory","last"):train(mode)
    else:raise ValueError(sys.argv[1])
