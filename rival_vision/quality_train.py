"""Fine-tune the existing CenterNet head and ResNet stages on the local GPU."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np

from strategy_v2.mini_dispatch_gpu import check_resources
from .quality_data import ROOT, TRAIN, VAL, H, W

DEST = ROOT/"results"/"quality"/"model"
BASE = ROOT/"results"/"v2"/"best.pt"
SEED, EPOCHS, BATCH = 9137, 5, 40


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def upload(torch, split, spec):
    first, n = spec
    images = torch.empty((n*2,H,W,3), dtype=torch.uint8, device="cuda")
    targets, hashes = [], {}
    old_first = {"train":810000, "val":820000}[split]
    for j, (file, seed) in enumerate((("mix"+split, old_first), ("near_"+split, first))):
        path = ROOT/"cache"/(file+".npz")
        hashes[file] = digest(path)
        with np.load(path) as data:
            labels = data["labels"]
            if labels.shape != (n,15) or labels[:,14].tolist()!=list(range(seed,seed+n)):
                raise ValueError(file+" labels / split mismatch")
            targets.append(labels)
        # Stream np.savez arrays in chunks without duplicating a whole split in RAM.
        with ZipFile(path) as z, z.open("images.npy") as f:
            fmt = np.lib.format
            if fmt.read_magic(f) != (1,0) or fmt.read_array_header_1_0(f) != ((n,H,W,3),False,np.uint8):
                raise ValueError("expected C-contiguous BGR bytes")
            for i in range(0,n,BATCH):
                rows = min(BATCH,n-i)
                a = np.frombuffer(f.read(rows*H*W*3),np.uint8).reshape(rows,H,W,3)
                images[j*n+i:j*n+i+rows].copy_(torch.from_numpy(a[:,:,:,::-1].copy()))
            if f.read(1):
                raise ValueError("image count mismatch")
    return images,torch.as_tensor(np.concatenate(targets),device="cuda"),hashes


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    if digest(BASE) != "b3efaca00b45ab63ef790d865821f0b6b81d3e3c0c2f4aef5edc56be86136918":
        raise ValueError("expected local epoch-4 checkpoint")
    print("preflight MiB",check_resources(startup=True),flush=True)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.42)
    from .train import Foot, losses, S
    import onnxruntime as ort
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    net = Foot()
    net.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu"))
    net.cuda().to(memory_format=torch.channels_last)
    ctypes.WinDLL("kernel32").K32EmptyWorkingSet(ctypes.c_void_p(-1))
    print(torch.cuda.get_device_name(),check_resources(),flush=True)
    tr, ty, h1 = upload(torch,"train",TRAIN)
    va, vy, h2 = upload(torch,"val",VAL)
    stats = dict(seed=SEED, device=torch.cuda.get_device_name(), torch=torch.__version__,
                 params=sum(p.numel() for p in net.parameters()), batch=BATCH, epochs=EPOCHS,
                 inputs={**h1,**h2,"base":digest(BASE)}, threshold=.45,
                 train=len(tr), val=len(va), records=[], selection="minimum mixed validation loss")
    dest.mkdir(exist_ok=False,parents=True)
    print("uploaded",len(tr),len(va),check_resources(),flush=True)
    y,x = torch.meshgrid(torch.arange(H//S,device="cuda"),torch.arange(W//S,device="cuda"),indexing="ij")
    grid = torch.stack([x,y])
    opt = torch.optim.AdamW([dict(params=net.features.parameters(),lr=.00008),
                             dict(params=net.head.parameters(),lr=.00032)],weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00002)
    amp = torch.amp.GradScaler("cuda")
    best = float("inf")
    start = monotonic()
    for epoch in range(EPOCHS):
        metrics = []
        for update,images,labels in ((True,tr,ty),(False,va,vy)):
            net.train(update)
            total = torch.zeros((),device="cuda")
            order = torch.randperm(len(images),device="cuda") if update else torch.arange(len(images),device="cuda")
            with torch.set_grad_enabled(update):
                for ids in order.split(BATCH):
                    if update:
                        opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.float16):
                        out = net(images[ids].permute(0,3,1,2))
                    loss = losses(out.float(),labels[ids],grid)
                    if update:
                        amp.scale(loss).backward()
                        amp.step(opt)
                        amp.update()
                    total += loss.detach()*len(ids)
            metrics.append(float(total/len(images)))
        if not np.isfinite(metrics).all():
            raise ValueError("nonfinite losses")
        scheduler.step()
        stats["records"].append(metrics)
        if metrics[1]<best:
            best,stats["selected"] = metrics[1],epoch+1
            torch.save(net.state_dict(),dest/"best.pt")
        print(epoch+1,metrics,round(monotonic()-start,1),check_resources(),flush=True)

    stats["seconds_train"] = round(monotonic()-start,2)
    net.load_state_dict(torch.load(dest/"best.pt",map_location="cuda",weights_only=True))
    net.eval()
    probe = torch.cat([va[:16],va[VAL[1]:VAL[1]+16]]).permute(0,3,1,2).contiguous()
    with torch.no_grad():
        ref = net(probe).cpu().numpy()
        torch.onnx.export(net,(probe[:1],),str(dest/"foot.onnx"),opset_version=17,dynamo=False,
                          input_names=["rgb"],output_names=["heat_and_offsets"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(dest/"foot.onnx"),opts,providers=["CPUExecutionProvider"])
    pred = np.concatenate([sess.run(None,{"rgb":a[None]})[0] for a in probe.cpu().numpy()])
    stats["gap"] = float(np.max(np.abs(ref-pred)))
    if not stats["gap"]<.002:
        raise ValueError("CPU ONNX differs from GPU FP32")
    stats["hashes"] = {p.name:digest(p) for p in [dest/"foot.onnx",dest/"best.pt"]}
    (dest/"fit.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n","utf8")
    (dest/"threshold.json").write_text(json.dumps(dict(model=stats["hashes"]["foot.onnx"],score=.45))+"\n","utf8")
    print("epoch, gap, peak MiB",stats["selected"],stats["gap"],torch.cuda.max_memory_allocated()//2**20)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path,nargs="?",default=DEST)
    run(**vars(parser.parse_args()))
