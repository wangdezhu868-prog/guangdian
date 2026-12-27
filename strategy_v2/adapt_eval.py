"""Held-out prefix evaluation, empirical policy payoff and repeat calibration."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from strategy_v2.adapt_net import OUT,ROOT,dataset,load,old_prediction,save,digest,RIVALS
from strategy_v2.adapt_plan import LABELS
from strategy_v2.gain_balanced_report import DIR,read,parse
from strategy_v2.mind_net import cls

def payoffs():
    """Only historical gain vs read results; no new test labels."""
    spec=read(DIR/"plan.json")
    assert tuple(spec["rivals"])==tuple(RIVALS)==LABELS
    totals=np.zeros((8,2),int)
    for tag in spec["domains"]:
        _,meta=parse(tag,spec)
        data=read(DIR/tag/"games.json")
        shape=(2,8,spec["n"],2)
        prof=np.array(data["assignment"]).reshape(shape)
        result=np.array(data["points"]).reshape(shape)
        valid=(result>=0).all(0).all(-1,keepdims=True)
        win=np.take_along_axis((result==1).astype(int),prof.argsort(0),axis=0)
        d=((win[1]-win[0])*valid).sum((1,2))
        assert d.tolist()==list(meta["delta_by_rival"].values())
        totals[:,0]+=d
        totals[:,1]+=valid.sum((1,2))*2
    return totals


def compat(x):
    return torch.cat([x[...,:5],x[...,7:8],x[...,12:13],x[...,11:12]],-1)


def metric(q,y):
    gt=y[:,:6]
    diff=(q[...,:8]-gt[...,:8]).square()
    direction=(q[:,0,:,:5].argmax(-1)==gt[:,0,:,:5].argmax(-1)).float()
    return torch.stack([direction,diff[:,1:,:,5].mean(1),diff[:,1:,:,6].mean(1),
                        diff[:,1:,:,7].mean(1),diff[:,0,:,:5].sum(-1)],1)


def ci(x,boards):
    x=x.cpu().numpy()
    boards=boards.cpu().numpy()
    draws=0
    for domain in np.unique(boards//10000):
        b=np.unique(boards[boards//10000==domain])
        per=np.array([[*x[boards==k].sum(0),np.sum(boards==k)] for k in b])
        rng=np.random.default_rng(12074+int(domain))
        draws=draws+per[rng.integers(len(b),size=(16384,len(b)))].sum(1)
    return np.percentile(draws[:,:-1]/draws[:, -1:],[2.5,97.5],axis=0).T.tolist()


def opportunities(x):
    ox=x[...,2]*3000.
    y=x[...,3]*1000.
    return torch.stack([(ox>=2080.)&(y.abs()<580.),ox<1640.],-1)


@torch.no_grad()
def main(smoke=False):
    dst=OUT/("smoke_model" if smoke else "model")
    names=("smoke",) if smoke else ("normal","random")
    fit=read(dst/"fit.json")
    net=load(dst=dst)
    d,ticks=dataset(names)
    for k in names:assert fit["inputs"][k]==digest(OUT/k/"data.pt")
    assert fit["code"]==digest(ROOT/"adapt_net.py")
    train=d["split"]<6
    test=(d["split"]==7) if not smoke else train
    assert smoke or not set(d["board"][test].tolist())&set(d["board"][~test].tolist())
    # Spontaneous one-way events for the same target on repeated baseline.
    hist=d["history"][train][:,:,-1]
    opp=opportunities(hist)&d["valid"][train][:,:,None]
    replay=d["target"][train][:,:,-1,1,8:10]
    floor=(replay*opp).sum((0,1))/opp.sum((0,1)).clamp_min(1)
    totals=payoffs()
    params=dict(roles=RIVALS,net_wins=totals[:,0].tolist(),games=totals[:,1].tolist(),
                payoff=(totals[:,0]/totals[:,1]).tolist(),floor=floor.tolist(),floor_n=opp.sum((0,1)).tolist(),
                empirical_source=digest(DIR/"audit.json"),onnx=fit["onnx"],model=fit["weights"])
    save(dst/"route.json",params)
    ok=d["valid"][test]
    target=d["target"][test][ok]
    boards=d["board"][test][:,None].expand_as(ok)[ok]
    logits,y=net.batch(d["tape"][test],ticks)
    freq=(logits/net.temp).softmax(-1).mean(0)
    ref=old_prediction(d)[test][ok]
    q=y[ok]
    final=net.blend(q,ref)
    gt=target[:,:6]
    role=d["role"][test]
    truth=role[:,None].expand_as(ok)[ok]
    style=freq[:,ticks][ok]
    name=["natural_accuracy","change_brier","leave_brier","return_brier","direction_brier"]
    a=metric(compat(ref),target)
    b=metric(q,target)
    c=metric(final,target)
    gap=c[:,:,1]-a[:,:,1]
    per=ci(gap,boards)
    def summarise(x):return dict(zip(name,x.mean(0).tolist()))
    base=cls(d["history"][test][ok][:,-1,4:6]*.90)
    output=dict(scope="held out boards, known controllers" if not smoke else "smoke only",n=len(gt),
        boards=len(boards.unique()),horizons_s=[1.2,3.,4.8],previous=summarise(a),lstm=summarise(b),
        calibrated=summarise(c),delta_3s=dict(zip(name,gap.mean(0).tolist())),ci_3s=dict(zip(name,per)),
        persistence=(base[:,None]==gt[:,0,:,:5].argmax(-1)).float().mean(0).tolist(),
        repeat_change=target[:,-1,:,5].mean(0).tolist(),observed_change=gt[:,1:,:,5].mean((0,1)).tolist(),
        style_accuracy=float((style.argmax(-1)==truth).float().mean()),
        style_acc_at_s={str(round(float(t)*.3,1)):float((freq[:,t].argmax(-1)==role).float().mean()) for t in ticks},
        confusion=torch.bincount(8*truth+style.argmax(-1),minlength=64).view(8,8).tolist(),
        policy_hash=digest(dst/"route.json"),source=digest(Path(__file__)),event={})
    eligible=opportunities(d["history"][test][ok][:,-1])
    for j,key in enumerate(("draw","recall")):
        k=eligible[:,j]
        pred=final[:,2+j,1,8+j]-final[:,2+j,1,10+j]
        actual=gt[:,2+j,1,8+j]-gt[:,2+j,1,10+j]
        record=[]
        for mask in (k,k&(pred>floor[j]),k&(pred<=floor[j])):
            record.append(dict(n=int(mask.sum()),actual_net=int(actual[mask].sum()),
                arm_only=int(gt[mask,2+j,1,8+j].sum()),base_only=int(gt[mask,2+j,1,10+j].sum()),
                prediction_sum=float(pred[mask].sum())))
        output["event"][key]=dict(zip(("all","above_floor","below_floor"),record))
    save(dst/"holdout.json",output)
    print(output["n"],output["style_accuracy"],output["delta_3s"],output["ci_3s"],output["event"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
