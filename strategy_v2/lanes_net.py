"""Action-conditioned trajectory mixtures on local observations. MultiPath + LIAM style supervision."""
from pathlib import Path
import copy,sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnxruntime as ort
from strategy_v2.watch_net import options,ce
from strategy_v2.watch_data import load,OUT as PREV,read,digest,ROOT
from strategy_v2.watch_collect import RIVALS,save
OUT=ROOT/"results"/"lanes"
MODEL=OUT/"model"
SPLITS=("train","random","verify","dr")
SEEDS=(713,897,521)
EPOCHS=20
MODES=12
LABELS=("style","weight","paths","command","change","alert")
ROLES=list(RIVALS)+["read","press"]
def design():
    return dict(source=digest(Path(__file__)),sets={k:digest(PREV/k/"manifest.json") for k in SPLITS},
        read=digest(ROOT/"watch_data.py"),seeds=list(SEEDS),epochs=EPOCHS,modes=MODES,roles=ROLES,
        splits="previous 4 Mini sets, complete matched first-four runs, board % 5 == 0 for model selection; new seeds for test",
        inputs="local [171,58] at t 0:0.60:102, no opponent ID or true position",
        outputs=list(LABELS),horizon=[1.2,3.],directions=["idle","home","attack","up","down"],
        arms=["read","probe","direct"],coords="metres, own goal at x0, y0 midline +y down, rival centers")
def training():
    fields=("x","board","role","trajectory","alerts","direction")
    data={k:[] for k in fields}
    for tag in SPLITS:
        d=load(tag)
        mask=d['ok'][:,:4].all(1)
        for k in fields:
            v=d[k][mask]
            if k=="trajectory":v=v[:,:3,:2,:2]
            if k in ("alerts","direction"):v=v[:,:3]
            data[k].append(v)
    return {k:np.concatenate(v) for k,v in data.items()}
def offset(x):
    return np.stack((x[:,-1,2]*3,x[:,-1,3]),1)
def cluster(d,tr):
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(101)
    shift=(d["trajectory"]-offset(d["x"])[:,None,None])/np.array([.6,1.2],np.float32)[None,None,:,None]
    _,_,centers=cv2.kmeans(shift[tr].reshape(-1,4).astype(np.float32),MODES,None,
          (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,.0001),16,cv2.KMEANS_PP_CENTERS)
    ids=((shift.reshape(-1,1,4)-centers)**2).sum(-1).argmin(1).reshape(-1,3)
    return centers.reshape(MODES,2,2),ids,shift

class History(nn.Module):
    def __init__(self,anchors):
        super().__init__()
        self.register_buffer("anchors",torch.as_tensor(anchors,dtype=torch.float32))
        self.register_buffer("scale",torch.tensor([.6,1.2]).view(1,1,1,2,1))
        self.project=nn.Sequential(nn.Linear(58,48),nn.SiLU())
        self.temporal=nn.GRU(48,64,batch_first=True)
        self.behavior=nn.Linear(64,10)
        self.dense=nn.Linear(64,4)
        self.joint=nn.Sequential(nn.Linear(64+58+10,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,96),nn.SiLU())
        self.out=nn.Linear(96,3*(5*MODES+16)+6)
    def forward(self,x):
        h=self.temporal(self.project(x))[0]
        style=self.behavior(h)
        body=self.joint(torch.cat([x[:,-1],h[:,-1],style[:,-1].softmax(-1)],1))
        y=self.out(body)
        z=y[:,:-6].reshape(-1,3,5*MODES+16)
        return (style,z[:,:,:MODES],z[:,:,MODES:5*MODES].reshape(-1,3,MODES,2,2)+self.anchors,
            z[:,:,-16:-1].reshape(-1,3,3,5),y[:,-6:].reshape(-1,2,3),z[:,:,-1],self.dense(h))
    def forecast(self,x):
        s,l,u,c,b,r,_=self(x)
        base=torch.stack((3*x[:,-1,2],x[:,-1,3]),1)[:,None,None,None]
        loc=base+u*self.scale
        loc=torch.stack((loc[...,0].clamp(.147,2.853),loc[...,1].clamp(-.853,.853)),-1)
        return s[:,-1].softmax(-1),l.softmax(-1),loc,c.softmax(-1),b.sigmoid(),r.sigmoid()

class Joint(nn.Module):
    def __init__(self,anchors):
        super().__init__()
        self.members=nn.ModuleList(History(anchors) for _ in SEEDS)
    def forward(self,x):
        preds=[m.forecast(x) for m in self.members]
        s,w,t,c,b,r=[torch.stack(v) for v in zip(*preds)]
        # Ensemble component identities are locked by shared anchors.
        paths=(t*w[...,None,None]).sum(0)/w.sum(0)[...,None,None].clamp_min(1.e-10)
        return s.mean(0),w.mean(0),paths,c.mean(0),b.mean(0),r.mean(0)

def loss(net,x,role,clusters,shift,dirs,alert):
    s,a,u,c,b,r,d=net(x)
    ix=torch.arange(len(x),device=x.device)[:,None]
    target=u[ix,torch.arange(3,device=x.device)[None],clusters]
    style=ce(s[:,20::10],role[:,None].expand_as(s[:,20::10,0]))
    k=x[:,:,2:4]
    # The auxiliary task uses future observations as labels, only in training.
    delta=torch.cat((k[:,1:-4]-k[:,:-5],k[:,5:]-k[:,:-5]),-1)
    aux=F.smooth_l1_loss(d[:,:-5],delta,beta=.075)
    effect=(dirs[:,1:]!=dirs[:,:1]).float()
    return (.50*style+2.0*aux+ce(a,clusters)+3*F.smooth_l1_loss(target,shift,beta=.15)+
            .7*ce(c,dirs)+.55*F.binary_cross_entropy_with_logits(b,effect)+
            .35*F.binary_cross_entropy_with_logits(r,alert))
def fit():
    assert read(OUT/"fit.json")==design()
    if (MODEL/"manifest.json").exists():raise FileExistsError(MODEL)
    MODEL.mkdir(exist_ok=True)
    start=time.monotonic()
    torch.set_num_threads(2)
    d=training()
    tr=d["board"]%5!=0
    assert not set(d["board"][tr])&set(d["board"][~tr])
    anchors,clusters,shift=cluster(d,tr)
    ten=lambda a:torch.as_tensor(a,device="cuda")
    data=[ten(v) for v in [d["x"],d["role"],clusters.astype(np.int64),shift,d["direction"],d["alerts"].astype(np.float32)]]
    train,val=[ten(np.flatnonzero(v)) for v in (tr,~tr)]
    meta=dict(plan=digest(OUT/"fit.json"),train=len(train),val=len(val),epochs=[],gpu=torch.cuda.get_device_name(),
              boards=[np.unique(d["board"][v]).tolist() for v in (tr,~tr)],
              prior=(d["direction"][tr,1:]!=d["direction"][tr,:1]).mean(0).tolist())
    joint=Joint(anchors).cuda()
    for i,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        net=History(anchors).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.006)
        scores=[]
        for epoch in range(EPOCHS):
            net.train()
            for sel in train[torch.randperm(len(train),device="cuda")].split(144):
                opt.zero_grad(set_to_none=True)
                z=loss(net,*[v[sel] for v in data])
                z.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            with torch.no_grad():
                s=sum(len(k)*float(loss(net,*[v[k] for v in data])) for k in val.split(256))/len(val)
            if not scores or s<min(scores):joint.members[i].load_state_dict(net.state_dict())
            scores.append(s)
        meta["epochs"].append(dict(curve=scores,selected=int(np.argmin(scores))+1))
        print(seed,meta["epochs"][-1]["selected"],min(scores),time.monotonic()-start,flush=True)
    joint.eval()
    model=MODEL/"lanes.onnx"
    torch.save(joint.state_dict(),MODEL/"lanes.pt")
    with torch.no_grad():
        x=data[0][val[:80]]
        answer=[v.cpu().numpy() for v in joint(x)]
    x=x.cpu()
    torch.onnx.export(joint.cpu(),(x[:1],),str(model),opset_version=17,dynamo=False,
        input_names=["x"],output_names=list(LABELS),dynamic_axes={k:{0:"batch"} for k in ("x",*LABELS)})
    result=ort.InferenceSession(str(model),providers=["CPUExecutionProvider"],sess_options=options()).run(None,{"x":x.numpy()})
    err=[float(np.max(np.abs(a-b))) for a,b in zip(answer,result)]
    assert max(err)<.001,err
    np.savez_compressed(MODEL/"fixtures.npz",x=x.numpy(),**dict(zip(LABELS,answer)))
    meta.update(seconds=time.monotonic()-start,weights=digest(MODEL/"lanes.pt"),onnx=digest(model),
        fixture=digest(MODEL/"fixtures.npz"),gpu_to_cpu=err,params=sum(m.numel() for m in joint.parameters()),roles=ROLES)
    save(MODEL/"manifest.json",meta)
    print(len(train),len(val),meta["params"],err,meta["seconds"])
def open_joint():
    m=read(MODEL/"manifest.json")
    assert read(OUT/"fit.json")==design() and m["plan"]==digest(OUT/"fit.json")
    assert m["weights"]==digest(MODEL/"lanes.pt")
    net=Joint(np.zeros((MODES,2,2),np.float32))
    net.load_state_dict(torch.load(MODEL/"lanes.pt",map_location="cpu",weights_only=True))
    return net.eval().cuda()

if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/"fit.json").exists():raise FileExistsError(OUT)
        save(OUT/"fit.json",design())
    elif sys.argv[1:]==["fit"]:fit()
    else:raise ValueError("freeze or fit")
