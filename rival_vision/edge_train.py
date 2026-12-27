"""GPU transfer learning for visible rectangles with the existing CenterNet heads."""
from argparse import ArgumentParser
from pathlib import Path
import ctypes
import json
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np

from strategy_v2.mini_dispatch_gpu import check_resources
from .edge_data import CACHE,ROOT,SPLITS,H,W
from .edge_view import SIZE,tensor,decode,choose
from .quality_train import digest

BASE = ROOT.parent/"quality"/"model"/"best.pt"
SEED,EPOCHS,BATCH = 18097,8,40


def batches(split):
    path = CACHE/(split+".npz")
    start,n = SPLITS[split]
    with np.load(path) as d:
        labels = d["labels"]
    if labels.shape!=(n,15) or labels[:,14].tolist()!=list(range(start,start+n)):
        raise ValueError("split mismatch")
    with ZipFile(path) as z,z.open("images.npy") as f:
        fmt = np.lib.format
        if fmt.read_magic(f)!=(1,0) or fmt.read_array_header_1_0(f)!=((n,H,W,3),False,np.uint8):
            raise ValueError("expected raw HWC images")
        for i in range(0,n,BATCH):
            count = min(BATCH,n-i)
            a = np.frombuffer(f.read(count*H*W*3),np.uint8).reshape(count,H,W,3)
            yield a,labels[i:i+count]
        if f.read(1):
            raise ValueError("trailing bytes")


def upload(torch,split):
    n = SPLITS[split][1]
    data = torch.empty((n,3,SIZE[1],SIZE[0]),device="cuda",dtype=torch.uint8,
                       memory_format=torch.channels_last)
    tags = np.empty((n,15),np.float32)
    for j,(ims,labels) in enumerate(batches(split)):
        ix = slice(j*BATCH,(j+1)*BATCH)
        data[ix].copy_(torch.from_numpy(np.concatenate([tensor(im) for im in ims])))
        tags[ix] = labels
    grid = tags.copy()
    grid[:,1:7] *= .5
    return data,torch.as_tensor(grid,device="cuda"),tags


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    print("preflight",check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.42)
    from .train import Foot,losses,S
    import onnxruntime as ort
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    key = digest(BASE)
    if key!=json.loads(BASE.with_name("fit.json").read_bytes())["hashes"]["best.pt"]:
        raise ValueError("incorrect near checkpoint")
    net = Foot()
    net.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    net.cuda().to(memory_format=torch.channels_last)
    ctypes.WinDLL("kernel32").K32EmptyWorkingSet(ctypes.c_void_p(-1))
    print(torch.cuda.get_device_name(),check_resources(),flush=True)
    tr,ty,_ = upload(torch,"train")
    val,vy,tags = upload(torch,"val")
    dest.mkdir(exist_ok=False,parents=True)
    stats = dict(inputs={s:digest(CACHE/(s+".npz")) for s in ("train","val")},base=key,
                 params=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),
                 torch=torch.__version__,seed=SEED,epochs=EPOCHS,batch=BATCH,size=list(SIZE),
                 selection="min val loss then max partial matches at validation >=.90 precision and 0 absent calls",
                 records=[])
    print("uploaded",len(tr),len(val),check_resources(),flush=True)
    y,x = torch.meshgrid(torch.arange(SIZE[1]//S,device="cuda"),torch.arange(SIZE[0]//S,device="cuda"),indexing="ij")
    grid = torch.stack([x,y])
    opt = torch.optim.AdamW([dict(params=net.features.parameters(),lr=.00018),
                             dict(params=net.head.parameters(),lr=.0007)],weight_decay=.01)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00002)
    amp = torch.amp.GradScaler("cuda")
    best = float("inf")
    start = monotonic()
    for epoch in range(EPOCHS):
        result = []
        for training,inputs,target in ((True,tr,ty),(False,val,vy)):
            net.train(training)
            total = torch.zeros((),device="cuda")
            order = torch.randperm(len(inputs),device="cuda") if training else torch.arange(len(inputs),device="cuda")
            with torch.set_grad_enabled(training):
                for idx in order.split(BATCH):
                    if training:
                        opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.float16):
                        out = net(inputs[idx])
                    loss = losses(out.float(),target[idx],grid)
                    if training:
                        amp.scale(loss).backward()
                        amp.step(opt)
                        amp.update()
                    total += loss.detach()*len(idx)
            result.append(float(total/len(inputs)))
        if not np.isfinite(result).all():
            raise ValueError("nonfinite objective")
        anneal.step()
        stats["records"].append(result)
        if result[1]<best:
            best,stats["epoch"] = result[1],epoch+1
            torch.save(net.state_dict(),dest/"best.pt")
        print(epoch+1,result,round(monotonic()-start,1),check_resources(),flush=True)
    stats["train_seconds"] = round(monotonic()-start,2)
    net.load_state_dict(torch.load(dest/"best.pt",map_location="cuda",weights_only=True))
    net.eval()
    with torch.no_grad():
        torch.onnx.export(net,(val[:1].contiguous(),),str(dest/"edge.onnx"),opset_version=17,
                          dynamo=False,input_names=["rgb"],output_names=["visible"])
        ref = torch.cat([net(a) for a in val.split(BATCH)]).cpu().numpy()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(dest/"edge.onnx"),cfg,providers=["CPUExecutionProvider"])
    pred = np.concatenate([runtime.run(None,{"rgb":i[None]})[0] for i in val.contiguous().cpu().numpy()])
    stats["gap"] = float(np.max(np.abs(ref-pred)))
    if not stats["gap"]<.002:
        raise ValueError("export mismatch")
    stats.update(onnx=digest(dest/"edge.onnx"),weights=digest(dest/"best.pt"))
    stats["selected"],stats["curve"] = choose([(t,decode(f)) for t,f in zip(tags,pred,strict=True)])
    (dest/"fit.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n","utf8",newline="\n")
    print(stats["epoch"],stats["gap"],stats["selected"])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path,nargs="?",default=ROOT/"model")
    run(**vars(parser.parse_args()))
