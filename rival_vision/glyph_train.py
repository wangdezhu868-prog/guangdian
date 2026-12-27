"""Batch reranker for D54 chess tops. Torchvision MobileNetV3 Small feature stages.
https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py
The network sees only physical image patches and outputs the fourteen match classes.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from time import monotonic
from pathlib import Path
from hashlib import sha256
import json
from vision_net.infer import CLASSES

ROOT=Path(__file__).resolve().parent
TARGET=ROOT/"results"/"glyph"
BANK=ROOT/"cache"/"glyph_bank.npz"
B=192
EPOCHS=24
S=48
def digest(p):return sha256(p.read_bytes()).hexdigest()

class Glyph(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=mobilenet_v3_small(weights=None,width_mult=.75).features[:7]
        c=self.features[-1].out_channels
        self.readout=nn.Sequential(nn.Conv2d(c,96,1,bias=False),nn.BatchNorm2d(96),nn.Hardswish(),
                                   nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.1),nn.Linear(96,14))
    def forward(self,bgr):
        im=(bgr.permute(0,3,1,2).float()-90.)/110.
        return self.readout(self.features(im))

def batch(data,mode,n=B):
    im,labels=data[mode]
    dev=im.device
    def rand(*s):return torch.rand(n,*s,device=dev)
    idx=torch.randint(len(im),(n,),device=dev)
    ang=rand()*6.283185
    a=(1.22+rand()*.06)
    cs,sn=ang.cos()*a,ang.sin()*a
    shift=torch.randn(n,2,device=dev).clamp(-2.,2.)*.117
    theta=torch.stack([cs,sn,shift[:,0],-sn,cs,shift[:,1]],1).reshape(-1,2,3)
    grid=F.affine_grid(theta,[n,3,S,S],align_corners=False)
    x=F.grid_sample(im[idx],grid,align_corners=False,padding_mode="border")
    smooth=F.avg_pool2d(x,3,1,1)
    x=x+(smooth-x)*rand(1,1,1)*.87
    x=torch.where((grid.square().sum(-1)>1.)[:,None],90.+rand(3,1,1)*140.,x)
    x=x*(.73+.5*rand(1,1,1))+rand(3,1,1)*22.-11.
    x=x+torch.randn_like(x)*3.
    return x.clamp_(0,255).permute(0,2,3,1).byte(),labels[idx]

def main():
    if (TARGET/"fit.json").exists():raise FileExistsError(TARGET)
    TARGET.mkdir(exist_ok=True)
    torch.manual_seed(271017)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    model=Glyph().cuda().to(memory_format=torch.channels_last)
    with np.load(BANK) as f:
        data={k:(torch.tensor(f[k],device="cuda").permute(0,3,1,2).float(),
                 torch.tensor(f[k+"_labels"],device="cuda",dtype=torch.long)) for k in ("train","validation")}
    val=[batch(data,"validation") for _ in range(6)]
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
    best=-1
    records=[]
    begin=monotonic()
    for e in range(EPOCHS):
        model.train()
        stat=torch.zeros(2,device="cuda")
        for j in range(60):
            x,y=batch(data,"train")
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            cost=F.cross_entropy(logits,y,label_smoothing=.02)
            cost.backward()
            opt.step()
            stat[0]+=cost.detach()
            stat[1]+=(logits.argmax(-1)==y).float().mean()
        schedule.step()
        model.eval()
        with torch.no_grad():
            acc=float(torch.stack([(model(x).argmax(-1)==y).float().mean() for x,y in val]).mean())
        if acc>best:
            best=acc
            index=e+1
            torch.save(model.state_dict(),TARGET/"best.pt")
        records.append([*(stat/60).tolist(),acc])
        if e==0 or (e+1)%4==0:print(e+1,records[-1],round(monotonic()-begin,2),flush=True)
    model.load_state_dict(torch.load(TARGET/"best.pt",map_location="cpu",weights_only=True))
    model.cpu().eval()
    x=val[0][0][:6].cpu()
    onnx=TARGET/"glyph.onnx"
    torch.onnx.export(model,x,onnx,dynamo=False,opset_version=17,input_names=["bgr"],output_names=["logits"],
                      dynamic_axes={"bgr":{0:"pieces"},"logits":{0:"pieces"}})
    import onnxruntime as ort
    so=ort.SessionOptions()
    so.intra_op_num_threads=so.inter_op_num_threads=1
    runtime=ort.InferenceSession(str(onnx),sess_options=so,providers=["CPUExecutionProvider"])
    errors=[]
    with torch.no_grad():
        for n in (1,5,14,32):
            x=val[0][0][:n].cpu()
            p=runtime.run(None,{"bgr":x.numpy()})[0]
            errors.append(float(np.max(np.abs(p-model(x).numpy()))))
    assert max(errors)<.001
    info=dict(params=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name(),seed=271017,
              frames=B*EPOCHS*60,bank=digest(BANK),source=digest(Path(__file__)),onnx=digest(onnx),
              weights=digest(TARGET/"best.pt"),validation="SIMLI.TTF",selected=index,peak=best,
              classes=CLASSES,trace=records,error=errors,seconds=monotonic()-begin)
    (TARGET/"fit.json").write_text(json.dumps(info,indent=2),"utf8")
    print(index,info["params"],best,errors)

if __name__=="__main__":main()
