"""Supplementary threshold fitting. Diagnostics are not a replacement or action gate."""
import numpy as np
from strategy_v2.g8_fit import fitting
from strategy_v2.g9_data import OUT,load,plate_bits,checked,digest,save,read,STEPS
from strategy_v2.g9_targets import diagnostic
from strategy_v2.g9_live import predict,OUTCOMES
from pathlib import Path


def counts(y,q,cut):
    p=q>=cut
    tp=int((p&y).sum())
    n=len(p)
    def ratio(a,b):
        return round(float(a/b),6) if b else None
    return dict(n=n,positives=int(y.sum()),alarms=int(p.sum()),tp=tp,fp=int(p.sum()-tp),fn=int(y.sum()-tp),
         precision=ratio(tp,p.sum()),recall=ratio(tp,y.sum()),f1=ratio(2*tp,y.sum()+p.sum()))


def train_one(tr,touch):
    bits=plate_bits(tr["measured"])
    ds=[diagnostic(tr,bits,j,touch) for j in range(6)]
    x=np.concatenate([a[0] for a in ds])
    y=np.concatenate([a[1] for a in ds])
    b=np.concatenate([tr["board"][a[2]] for a in ds])
    out=np.zeros_like(y)
    for fold in range(4):
        test=b%4==fold
        model,_=fitting("forest",x[~test],y[~test])
        out[test]=predict(x[test],model)
    result={}
    for i in (1,3,4,5):
        tp=[]
        for c in np.arange(.01,.91,.01).round(2):
            stat=counts(y[:,i]>0,out[:,i],c)
            tp.append(dict(cut=float(c),**stat))
        result[OUTCOMES[i]]=max(tp,key=lambda r:(r["f1"],r["cut"]))
    return result


def train():
    path=OUT/"warning.json"
    if path.exists():
        return
    tr=load("train")
    new=dict(design="Supplementary. Max F1 on pooled 3..6s training OOF (4 layout folds), .01 grid. No navigation overrides.",
             data=digest(OUT/"fit.json"),code=digest(Path(__file__)))
    for name in ("fused","vision"):
        new[name]=train_one(tr,name=="fused")
        print(name,new[name]["same_but_slow"],flush=True)
    save(path,new)


def test():
    from strategy_v2.g9_report import contrast
    path=OUT/"warning.json"
    r=read(path)
    checked(r["code"]==digest(Path(__file__)) and r["data"]==digest(OUT/"fit.json"),"Warning threshold")
    d=load("test")
    bits=plate_bits(d["measured"])
    result=dict(fit=digest(path),report=digest(OUT/"report.json"))
    for name in ("fused","vision"):
        bench=result[name]={}
        sensor=name=="fused"
        with np.load(OUT/("diagnostic.npz" if sensor else "vision_diagnostic.npz")) as f:
            p=dict(f)
        for j,t in enumerate(STEPS[:6]):
            x,y,k=diagnostic(d,bits,j,sensor)
            q=predict(x,p)
            row=bench[str(t)]={}
            for i in (1,3,4,5):
                label=OUTCOMES[i]
                m=r[name][label]["cut"]
                row[label]=counts(y[:,i]>0,q[:,i],m)
            choices=q[:,4]>=r[name]["same_but_slow"]["cut"]
            row["alarm_wins"]=int(y[choices,-1].sum())
    with np.load(OUT/"predictions.npz") as f:
        g8=f["g8"]
        fused=f["action"]
    switch=result["explore"]={}
    touched=bits[:,8].any(-1)
    for key,ok in (("signal",touched),("no_signal",~touched),("own_current_oracle",d["labels"][:,0,0,1]),
                    ("other_or_none_oracle",~d["labels"][:,0,0,1])):
        row=switch[key]={}
        for name,act in (("g8",g8),("fused",fused),("race",np.full(len(g8),2))):
            value=contrast(d,np.where(ok,act,0))
            row[name]=dict(n=int((ok&d["keep"]).sum()),requests=value["requests"],before_after=value["selected_before_after"],
                    paired=value["primary"],domains=value["domains"],rivals=value["rivals"])
    save(OUT/"warning_report.json",result)
    for name in ("fused","vision"):
        print(name,result[name]["28"]["same_but_slow"])


if __name__=="__main__":
    train()
    test()
