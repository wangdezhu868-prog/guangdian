"""Evaluate the retained online sensor forecasts on new full matches."""
import argparse
import json
from pathlib import Path
import torch
from strategy_v2.flow_arena import OUT
from strategy_v2.paired_review import save


def assess(folder,profile):
    data=torch.load(folder/(profile+".pt"),map_location="cuda",weights_only=True)
    ctx=data["context"].float()
    pred=data["now"]
    true=data["measure"]
    raw=json.loads((folder/"raw.json").read_text("utf8"))
    valid=ctx.new_tensor(raw[profile]["points"])>=0.
    near=(ctx[:,:,10]<.17)&(ctx[:,:,11].abs()<.27)&valid
    base=ctx[:,:,3:5]*15.
    estimates={}
    for label,z in (("tracker",base),("recurrent",pred[...,:2])):
        e=(z-true[:,:,:2]).abs()
        own=z[...,0]>=1.
        has=true[...,0]>0.
        estimates[label]=dict(mae=e[:,valid].mean((0,1)).tolist(),
                near_true_positive=int((near&has&own).sum()),near_false_negative=int((near&has&~own).sum()),
                near_false_positive=int((near&~has&own).sum()),near_true_negative=int((near&~has&~own).sum()))
    empty=(base[...,0]<=0.)&near&(true[...,0]>0.)
    scale=ctx.new_tensor([3000.,1000.])
    ref=torch.stack([ctx[...,10]+ctx[...,23], ctx[...,11]+2.*ctx[...,24]],-1)*scale
    pos=ref+ctx[...,25:27]*780.
    pos=torch.minimum(pos.clamp(min=ctx.new_tensor([150.,-850.])),ctx.new_tensor([2850.,850.]))
    future=true[4:,:,3:]*scale
    mask=(ctx[4:,:,148]>.5)&(ctx[:-4,:,22]>.5)&valid
    def deviation(x):
        return float((future-x[:-4]).norm(dim=-1)[mask].mean())
    # Mark actual starts that remain in the same instruction for the full horizon.
    act=data["action"].long()
    block=(act!=act.roll(1,0)).int().cumsum(0)
    chosen=data["options"].gather(2,act[...,None,None,None].expand(-1,-1,1,3,5)).squeeze(2)
    scores={}
    for j,k in enumerate((4,16,30)):
        keep=(block[:-k]==block[k-1:-1])&valid
        scores[str(round(.3*k,1))]=dict(samples=int(keep.sum()),
            score_mae=(chosen[:-k,:,j,:2]-true[k:,:,:2]).abs()[keep].mean(0).tolist())
    return dict(estimated=estimates,tracking_gap=int(empty.sum()),recovered=int((empty&(pred[...,0]>=1.)).sum()),
                opponent_1p2s_mm=dict(hold=deviation(ref),linear=deviation(pos),recurrent=deviation(pred[...,4:]*scale)),
                sustained_actions=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    root=p.parse_args().root
    candidate=json.loads((root/"selection.json").read_text("utf8"))["candidate"]
    reports={s:assess(root/s,candidate) for s in ("test","test_dr")}
    save(root/"forecast.json",reports)
    print(reports)
