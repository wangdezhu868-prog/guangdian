"""Domain randomisation extension. Keep CAD geometry strictly sealed until evaluation."""
from argparse import Namespace
from pathlib import Path
import json
from hashlib import sha256
import time

import cv2
import numpy as np
import torch
from .scenes import scene,H,W,ROOT
from .train import Foot,losses,export_and_check,OUT,S


def dataset(name,seed,n):
    file=ROOT/"cache"/(name+".npz")
    if not file.exists():
        image=np.empty((n,H,W,3),np.uint8)
        tag=np.empty((n,15),np.float32)
        for i in range(n):
            image[i],tag[i]=scene(seed+i,novel=(i%2==1))
        np.savez(file,images=image,labels=tag)
    with np.load(file) as d:
        assert d["labels"][:,14].tolist()==list(range(seed,seed+n))
        return torch.from_numpy(d["images"][:,:,:,::-1].copy()).pin_memory(),torch.from_numpy(d["labels"]).cuda()


def run():
    torch.set_num_threads(2)
    torch.manual_seed(8407)
    cv2.setNumThreads(1)
    dst=OUT/"v2"
    dst.mkdir(exist_ok=True)
    if (dst/"fit.json").exists():raise FileExistsError(dst)
    source=OUT/"v1"/"best.pt"
    launch=dict(initial=sha256(source.read_bytes()).hexdigest(),train=[810000,2000],val=[820000,320],
                unseen=[830000,800],seed=8407,geometry="train adds arch, CAD remains evaluation-only",
                epochs=5,batch=40,forecasts="v2 checkpoint by minimum validation loss; threshold on mixed validation")
    (dst/"plan.json").write_text(json.dumps(launch,indent=2),encoding="utf8")
    model=Foot().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(source,map_location="cuda",weights_only=True))
    train,ty=dataset("mixtrain",*launch["train"])
    val,vy=dataset("mixval",*launch["val"])
    print("mixed training",len(ty),len(vy),flush=True)
    y,x=torch.meshgrid(torch.arange(H//S,device="cuda"),torch.arange(W//S,device="cuda"),indexing="ij")
    grid=torch.stack([x,y])
    opt=torch.optim.AdamW([dict(params=model.features.parameters(),lr=.00012),
                           dict(params=model.head.parameters(),lr=.00055)],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,launch["epochs"],eta_min=.00002)
    amp=torch.amp.GradScaler("cuda")
    best=float("inf")
    history=[]
    start=time.monotonic()
    for epoch in range(launch["epochs"]):
        metrics=[]
        for update,inputs,target in ((True,train,ty),(False,val,vy)):
            model.train(update)
            total=torch.zeros((),device="cuda")
            order=torch.randperm(len(inputs)) if update else torch.arange(len(inputs))
            with torch.set_grad_enabled(update):
                for idx in order.split(launch["batch"]):
                    xx=inputs[idx].cuda(non_blocking=True).permute(0,3,1,2)
                    if update:opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.float16):
                        p=model(xx)
                    loss=losses(p.float(),target[idx.cuda()],grid)
                    if update:
                        amp.scale(loss).backward()
                        amp.step(opt)
                        amp.update()
                    total+=loss.detach()*len(idx)
            metrics.append(float(total/len(inputs)))
        scheduler.step()
        history.append(metrics)
        if metrics[1]<best:
            best=metrics[1]
            selected=epoch+1
            torch.save(model.state_dict(),dst/"best.pt")
        elapsed=time.monotonic()-start
        print(epoch+1,metrics,elapsed,flush=True)
        (dst/"progress.json").write_text(json.dumps(dict(selected=selected,history=history,seconds=elapsed)),encoding="utf8")
    export_and_check(Namespace(**launch),dst,model,val,len(train),selected,history,elapsed)
    stats=json.loads((dst/"fit.json").read_text("utf8"))
    stats.update(initial_checkpoint=launch["initial"],seed=launch["seed"],source=sha256(Path(__file__).read_bytes()).hexdigest())
    (dst/"fit.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    dataset("mixhold",*launch["unseen"])


if __name__=="__main__":
    run()
