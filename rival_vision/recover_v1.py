"""One-time recovery: export v1's already selected CUDA checkpoint in FP32.
The previous export check mixed TF32 vs FP32. Preserve its evidence.
"""
from argparse import Namespace
import torch
import json
from .train import OUT,Foot,export_and_check,data,losses,H,W,S
from hashlib import sha256

# Captured epoch summaries. Last epoch's log line unavailable after the exception.
SUMMARY=[[4.6589,1.8804],[1.647,1.5561],[1.2343,1.3516],[1.0284,1.2666],
 [.8726,1.2464],[.7529,1.2145],[.6537,1.2977],[.5594,1.2142],[.4812,1.2536],
 [.415,1.2475],[.3678,1.2873],[.3204,1.274],[.283,1.3229],[.2502,1.3337],[.2208,1.3519],None]


def recover():
    torch.set_num_threads(2)
    dst=OUT/"v1"
    if (dst/"fit.json").exists():raise FileExistsError(dst)
    args=Namespace(epochs=16,batch=32)
    net=Foot().cuda().to(memory_format=torch.channels_last).eval()
    net.load_state_dict(torch.load(dst/"best.pt",weights_only=True,map_location="cuda"))
    va,vy=data("val")
    yy,xx=torch.meshgrid(torch.arange(H//S,device="cuda"),torch.arange(W//S,device="cuda"),indexing="ij")
    grid=torch.stack([xx,yy])
    total=0.
    with torch.no_grad():
        for i in range(0,len(va),32):
            x=va[i:i+32].cuda().permute(0,3,1,2)
            with torch.autocast("cuda",dtype=torch.float16):
                y=net(x)
            total+=len(x)*float(losses(y.float(),vy[i:i+32],grid))
    val=total/len(va)
    print("saved checkpoint val",val,flush=True)
    assert abs(val-1.2142)<.002
    note=dict(checkpoint=sha256((dst/"best.pt").read_bytes()).hexdigest(),original_gap=.011370182037353516,
               independent_cpu_gap=7.6293945e-06,independent_cuda_no_tf32_gap=1.001358e-05,
               validation=val,selected_from="captured round 8 and best.pt file timestamp",last_log="not preserved")
    (dst/"recovery.json").write_text(json.dumps(note,indent=2),encoding="utf8")
    export_and_check(args,dst,net,va,3100,8,SUMMARY,None)


if __name__=="__main__":
    recover()
