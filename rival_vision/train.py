"""Centre keypoint detector. ResNet18 early stages + CenterNet focal and offset heads.
Uses the virtual ground centre instead of the visible bounding box centre.
"""
import argparse
from hashlib import sha256
import json
import time
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from .scenes import ROOT,OUT,H,W

WEIGHT="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
S=8


class Foot(nn.Module):
    def __init__(self):
        super().__init__()
        path=Path(torch.hub.get_dir())/"checkpoints"/"resnet18-f37072fd.pth"
        if not path.exists() or sha256(path.read_bytes()).hexdigest()!=WEIGHT:
            raise ValueError("Cache the official torchvision resnet18-f37072fd.pth first")
        encoder=resnet18(weights=None)
        encoder.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.features=nn.Sequential(*list(encoder.children())[:6])
        self.head=nn.Sequential(nn.Conv2d(128,80,3,1,1,bias=False),nn.BatchNorm2d(80),nn.ReLU(),
                                nn.Conv2d(80,7,1))
        self.head[-1].bias.data[0]=-2.19
        self.register_buffer("mean",torch.tensor([.485,.456,.406]).reshape(1,3,1,1)*255.)
        self.register_buffer("scale",torch.tensor([.229,.224,.225]).reshape(1,3,1,1)*255.)

    def forward(self,rgb):
        return self.head(self.features((rgb.float()-self.mean)/self.scale))


def losses(out,lab,grid):
    # Official CenterNet modified focal loss and centre-gathered regression.
    pos=lab[:,0]
    center=lab[:,1:3]/S
    cell=center.floor().clip(min=0)
    i=cell[:,0].long().clamp(max=W//S-1)
    j=cell[:,1].long().clamp(max=H//S-1)
    distance=(grid[None]-cell[:,:,None,None]).square().sum(1)
    wh=(lab[:,5:7]-lab[:,3:5]).amin(1)
    radius=(wh/65.).clamp(.75,2.5)
    gt=(-.5*distance/radius[:,None,None]**2).exp()*pos[:,None,None]
    peak=gt==1
    p=out[:,0].sigmoid().clamp(1e-5,1-1e-5)
    det=-torch.where(peak,(1-p).square()*p.log(),p.square()*(1-gt)**4*torch.log1p(-p)).sum()
    reg=out[torch.arange(len(pos),device=out.device),1:,j,i]
    sub=reg[:,:2]-(center-cell)
    delta=(reg[:,2:]-(lab[:,3:7]/S-center.repeat(1,2))).abs().sum(1)
    denom=pos.sum().clamp(min=1.)
    return (det+((2*sub.abs().sum(1)+.12*delta)*pos).sum())/denom


def data(name):
    with np.load(ROOT/"cache"/(name+".npz")) as d:
        # Keep bytes in host memory and stream minibatches to the GPU.
        return torch.from_numpy(d["images"][:,:,:,::-1].copy()).pin_memory(),torch.from_numpy(d["labels"]).cuda()


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(4362)
    np.random.seed(4362)
    if not torch.cuda.is_available():raise RuntimeError("CUDA is required")
    dst=OUT/args.run
    dst.mkdir(parents=True,exist_ok=True)
    if (dst/"fit.json").exists(): raise FileExistsError(dst)
    model=Foot().cuda().to(memory_format=torch.channels_last)
    y,x=torch.meshgrid(torch.arange(H//S,device="cuda"),torch.arange(W//S,device="cuda"),indexing="ij")
    grid=torch.stack([x,y])
    tr,ty=data("train")
    va,vy=data("val")
    opt=torch.optim.AdamW([dict(params=model.features.parameters(),lr=.0005),
                           dict(params=model.head.parameters(),lr=.002)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00003)
    amp=torch.amp.GradScaler("cuda")
    best=float("inf")
    records=[]
    t=time.monotonic()
    for epoch in range(args.epochs):
        means=[]
        for training,img,labels in ((True,tr,ty),(False,va,vy)):
            model.train(training)
            total=torch.zeros((),device="cuda")
            order=torch.randperm(len(img)) if training else torch.arange(len(img))
            with torch.set_grad_enabled(training):
                for idx in order.split(args.batch):
                    batch=img[idx].cuda(non_blocking=True).permute(0,3,1,2)
                    if training:opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda",dtype=torch.float16):
                        logits=model(batch)
                    loss=losses(logits.float(),labels[idx.cuda()],grid)
                    if training:
                        amp.scale(loss).backward()
                        amp.step(opt)
                        amp.update()
                    total+=loss.detach()*len(idx)
            means.append(float(total/len(img)))
        sched.step()
        if means[1]<best:
            best=means[1]
            selected=epoch+1
            torch.save(model.state_dict(),dst/"best.pt")
        records.append(means)
        (dst/"progress.json").write_text(json.dumps(dict(selected=selected,
               records=records,epochs=args.epochs,batch=args.batch,device=torch.cuda.get_device_name(),
               seconds=round(time.monotonic()-t,1)),indent=2),encoding="utf8")
        print(epoch+1,[round(z,4) for z in means],round(time.monotonic()-t,1),flush=True)
    export_and_check(args,dst,model,va,len(ty),selected,records,round(time.monotonic()-t,1))


def export_and_check(args,dst,model,va,ntrain,selected,records,seconds):
    model.load_state_dict(torch.load(dst/"best.pt",map_location="cuda",weights_only=True))
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model.eval()
    batch=va[:1].cuda().permute(0,3,1,2).contiguous()
    torch.onnx.export(model,(batch,),str(dst/"foot.onnx"),opset_version=17,dynamo=False,
                      input_names=["rgb"],output_names=["heat_and_offsets"])
    import onnxruntime as ort
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=2
    ses=ort.InferenceSession(str(dst/"foot.onnx"),cfg,providers=["CPUExecutionProvider"])
    with torch.no_grad():
        x=va[:32].cuda().permute(0,3,1,2).contiguous()
        ref=model(x).cpu().numpy()
        pred=np.concatenate([ses.run(None,{"rgb":i[None]})[0] for i in x.cpu().numpy()])
        gap=float(np.max(np.abs(ref-pred)))
        assert gap<.002,gap
    sources=[Path(__file__),ROOT/"scenes.py",dst/"best.pt",dst/"foot.onnx"]
    stats=dict(device=torch.cuda.get_device_name(),params=sum(p.numel() for p in model.parameters()),
               initial=WEIGHT,selected=selected,records=records,gap=gap,seed=4362,
               batch=args.batch,train=ntrain,val=len(va),seconds=seconds,epochs=args.epochs,
               tf32_export=False,
               hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sources})
    (dst/"fit.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf8")
    print(selected,gap,stats["params"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="v1")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--epochs",type=int,default=16)
    train(p.parse_args())
