"""G10 exploratory test of G9 reused layouts. CPU only, no simulator import."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
from pathlib import Path
import numpy as np
from strategy_v2.g10_inputs import TIMES,BENCH,SIZES,BINARY,RESPONSE,DRIFT,EVENT,DIRECTION
from strategy_v2.g10_data import OUT,ROOT,digest,read,checked,save,load,values,source_hashes
from strategy_v2.g10_live import predict
from strategy_v2.g10_window import windows,forest
from strategy_v2.g9_data import load as baseline_load
from strategy_v2.g9_targets import diagnostic,stage,response
from strategy_v2.g9_inputs import plate_bits
from strategy_v2.g6_report import paired_gain
from strategy_v2.g7_report import auc
from strategy_v2.g8_live import predict as old_predict,read_model

G9=OUT.parent/"g9"
ID=np.array([TIMES.index(t) for t in BENCH])
OLD=[1,3,4,5,None,None,11]


def verify():
    tr=read(OUT/"plan.json")
    fit=read(OUT/"fit.json")
    control=read(OUT/"static.json")
    special=read(OUT/"window.json")
    checked(tr["sources"]==source_hashes("train")==special["sources"]==control["source"],"Training changes")
    checked(digest(OUT/"plan.json")==fit["plan"] and digest(OUT/"limits.json")==fit["limits"],"Plan")
    for name,h in {**tr["code"],**special["code"]}.items():
        checked(digest(ROOT/name)==h,"Changed "+name)
    for name,h in {**special["fit"],**{n:p["sha256"] for n,p in fit["models"].items()},
            **{"static_"+m:v["sha256"] for m,v in control["files"].items()}}.items():
        checked(digest(OUT/(name+".npz"))==h,"Weights "+name)
    for file,h in read(G9/"fit.json")["hashes"].items():
        checked(digest(G9/file)==h,"G9 changed")
    return dict(fit=digest(OUT/"fit.json"),window=digest(OUT/"window.json"),static=digest(OUT/"static.json"),
           g9=digest(G9/"fit.json"),report=digest(Path(__file__)),test=source_hashes("test"))


def original(d,b):
    checked(np.array_equal(d["board"],b["board"]) and np.array_equal(d["side"],b["side"]),"Board alignment")
    pads=plate_bits(b["measured"])
    pred=np.zeros((len(pads),len(ID),7))
    pred[:]=np.nan
    react=np.zeros((len(pads),3))
    model=read_model(G9/"diagnostic.npz")
    for j,t in enumerate(ID):
        x,y,k=diagnostic(b,pads,j)
        checked(np.array_equal(k,d["active"][:,t]),"Live mask")
        p=old_predict(x,model)
        for i,a in enumerate(OLD):
            if a is None:
                continue
            checked(np.array_equal(y[:,a],d["binary"][k,t,i]),"Label mismatch "+BINARY[i])
            pred[k,j,i]=p[:,a]
        if j<2:
            v,m,_=stage(b,pads,j)
            labels=response(b,j)
            w=old_predict(v,read_model(G9/("response_%d.npz"%j))).reshape(len(v),-1,3)
            for col,arm in enumerate([0] if j==0 else [1,2]):
                valid=m[:,col]&(labels[:,col]!=2)
                expected=np.where(valid,labels[:,col],-1)
                checked(np.array_equal(expected,d["response"][:,t,arm]),"Counterfactual mismatch")
                react[:,arm]=w[:,col,1]/w[:,col,:2].sum(-1).clip(1.e-8)
    return pred,react


def model(key):
    return read_model(OUT/(key+".npz"))


def batched(x,net):
    return np.concatenate([forest(x[i:i+300],net) for i in range(0,len(x),300)])


def evaluate(x,mode,prefix=""):
    shape=(len(x),len(ID),-1)
    tree=batched(windows(x)[:,ID-4].reshape(len(x)*len(ID),-1),model(prefix+"window_"+mode)).reshape(shape)
    recurrent=predict(x,model(prefix+mode))[:,ID]
    return recurrent,tree


def scores(y,p,cut=None):
    y=np.asarray(y,bool)
    checked(np.isfinite(p).all(),"Bad scores")
    pos=int(y.sum())
    if not pos or pos==len(y):
        area=None
    else:
        u,rev,n=np.unique(p,return_inverse=True,return_counts=True)
        rank=np.cumsum(n)-.5*(n-1.)
        area=round(float((rank[rev[y]].sum()-pos*(pos+1)/2.)/(pos*(len(y)-pos))),5)
    row=dict(n=len(y),positives=pos,brier=round(float(np.mean((p-y)**2)),6),auc=area)
    if cut is not None:
        hit=p>=cut
        tp=int((hit&y).sum())
        count=int(hit.sum())
        row.update(cut=cut,alarms=count,tp=tp,fp=count-tp,fn=pos-tp,precision=round(tp/max(1,count),5),
                 recall=round(tp/max(1,pos),5),f1=round(2*tp/max(1,count+pos),5))
    return row


def multi(y,q):
    ref=np.eye(q.shape[1])[y]
    checked(np.allclose(q.sum(1),1.,atol=2.e-5),"Class normalization")
    return dict(n=len(y),counts=ref.sum(0).astype(int).tolist(),accuracy=round(float((q.argmax(1)==y).mean()),5),
          brier=round(float(((q-ref)**2).sum(1).mean()),6))


def summaries(d,models,limits,sub):
    k=d["active"][:,ID]&sub
    target=d["binary"][:,ID][k]
    out={}
    for i,name in enumerate(BINARY):
        row=out[name]={}
        for mode,values0 in models.items():
            if i>=values0.shape[2] or mode=="g9" and OLD[i] is None:
                continue
            p=values0[:,:,i][k]
            row[mode]=scores(target[:,i],p,limits.get(mode,{}).get(name))
    return out


def compare(d,models,tick=True):
    k=d["active"][:,ID]
    if tick:
        k=k&(np.array(BENCH)==28)[None]
    ids,ts=np.nonzero(k)
    results={}
    for i,v in enumerate(BINARY):
        r=results[v]={}
        y=d["binary"][ids,ID[ts],i]
        for a,b in (("fused","vision"),("fused","g9"),("window_fused","window_vision"),("window_fused","g9"),
                    ("window_fused","fused")):
            if (b=="g9" and OLD[i] is None) or i>=models[a].shape[-1]:
                continue
            err=(models[a][ids,ts,i]-y)**2-(models[b][ids,ts,i]-y)**2
            r[a+"_minus_"+b]=paired_gain(err,d["board"][ids],d["domain"][ids])
    return results


def rivals(d,tr,models,sub):
    k=d["active"][:,ID]&sub
    ids,ts=np.nonzero(k)
    b=d["board"][ids]
    block=d["domain"][ids]
    out={}
    for name,idx in (("event",1),("drift",2),("direction",3)):
        a=sum(SIZES[:idx])
        l=SIZES[idx]
        y=d[name][:,ID][k]
        group=out[name]={}
        freq=[]
        for j in ID:
            live=tr["active"][:,j]
            freq.append(np.bincount(tr[name][live,j],minlength=l)/live.sum())
        preds={mode:v[:,:,a:a+l][k] for mode,v in models.items() if v.shape[2]>=a+l}
        preds["frequency"]=np.asarray(freq)[ts]
        for mode,q in preds.items():
            item=group[mode]=dict(all=multi(y,q))
            if mode=="fused":
                ref=np.eye(l)[y]
                def residual(alt):
                    return ((q-ref)**2-(preds[alt]-ref)**2).sum(1)
                for h in ("vision","static_fused","frequency"):
                    if h in preds:
                        item["delta_vs_"+h]=paired_gain(residual(h),b,block)
            if idx==1:
                z=(y==1)|(y==2)
                p=q[z,2]/q[z,1:3].sum(1).clip(1.e-9)
                item.update(new=scores((y>0)&(y<4),q[:,1:4].sum(1),.5),
                       side=scores(y[z]==2,p),side_accuracy=round(float(((p>=.5)==(y[z]==2)).mean()),5))
            if idx==3:
                z=y<5
                item["live_accuracy"]=round(float((q[z,:5].argmax(1)==y[z]).mean()),5)
        if idx==1:
            x=d["x"][ids,ID[ts]]
            v=(x[:,11]>.5)
            observed=(x[:,20]+x[:,21]>=0)
            for key,z in (("seen",v),("unseen",~v)):
                z=z&((y==1)|(y==2))
                if z.any():
                    group[key]=dict(n=int(z.sum()),accuracy={mode:round(float(((q[z,2]>=q[z,1])==(y[z]==2)).mean()),5)
                       for mode,q in preds.items()})
                    if key=="seen":
                        group[key]["same_half"]=round(float((observed[z]==(y[z]==2)).mean()),5)
    return out


def responses(d,models,old):
    result={}
    for i,name in enumerate(RESPONSE):
        j=0 if i==0 else 1
        y=d["response"][:,ID[j],i]
        k=y>=0
        q={m:v[:,j,-3+i][k] for m,v in models.items() if m in ("vision","fused")}
        q["g9"]=old[k,i]
        row=result[name]={m:scores(y[k],v) for m,v in q.items()}
        row["delta_vs_g9"]=paired_gain((q["fused"]-y[k])**2-(q["g9"]-y[k])**2,d["board"][k],d["domain"][k])
    return result


def outcomes(d,original_data,models,limits):
    bits=plate_bits(d["force"])
    report={}
    for j,t in enumerate(BENCH[:3]):
        i=ID[j]
        k=d["active"][:,i]
        alerts=report[str(t)]={}
        current=d["binary"][:,i,0]
        slow=d["binary"][:,i,2]
        sig=bits[:,t-12].any(1)
        def stats(mask):
            a=k&mask
            w=original_data["win"][a]
            return dict(n=len(w),own=int(current[a].sum()),slow=int(slow[a].sum()),signals=int(sig[a].sum()),
                        wins=w[:,[0,1,2] if j==0 else [0,1,3,4] if j==1 else [0]].sum(0).astype(int).tolist())
        alerts["raw"]={name:stats(mask) for name,mask in (("signal",sig),("silent",~sig),("signal_no_own",sig&~current),
                    ("silent_own",~sig&current),("own",current),("slow",slow),
                    ("continuous",d["binary"][:,i,4]),("advanced",d["binary"][:,i,1]))}
        for m in ("window_fused","window_vision","g9","fused"):
            row=alerts[m]={}
            for col in (0,2):
                name=BINARY[col]
                y=d["binary"][:,i,col]
                fire=models[m][:,j,col]>=limits[m][name]
                row[name]={label:stats(mask) for label,mask in (("tp",fire&y),("fp",fire&~y),("fn",~fire&y),("tn",~fire&~y),
                                    ("missed_despite_signal",~fire&y&sig),("fire_without_pressure",fire&~sig))}
    return report


def main():
    metadata=verify()
    policy=dict(selection="Use specialized 5-frame forest for first six labels because mean F1 exceeds recurrent control on validation. Use recurrent for opponent and win only.",
                evidence=metadata)
    if (OUT/"deployment.json").exists():
        old_deploy=read(OUT/"deployment.json")
        checked(policy["selection"]==old_deploy["selection"] and all(v==old_deploy["evidence"][k]
                for k,v in metadata.items() if k!="report"),"Deployment changed")
    else:
        save(OUT/"deployment.json",policy)
    tr=load("train")
    d=load("test")
    checked(set(tr["board"]).isdisjoint(d["board"]),"Holdout overlap")
    b=baseline_load("test")
    old,r=original(d,b)
    models={"g9":old}
    limits=read(OUT/"limits.json")
    limits.update({"window_"+m:v for m,v in read(OUT/"window.json")["limits"].items()})
    limits["g9"]={m:v["cut"] for m,v in read(G9/"warning.json")["fused"].items()}
    cross={}
    for mode in ("vision","fused"):
        x=values(d,mode=="fused")
        models[mode],models["window_"+mode]=evaluate(x,mode)
        q=batched(x[:,ID].reshape(len(x)*len(ID),-1),model("static_"+mode))
        models["static_"+mode]=q.reshape(len(x),len(ID),-1)
        for dom,prefix in ((1,"standard_only_"),(0,"random_only_")):
            k=d["domain"]==dom
            q,u=evaluate(x[k],mode,prefix)
            for name,v in ((mode,q),("window_"+mode,u)):
                if name not in cross:
                    cross[name]=np.zeros_like(models[name])
                cross[name][k]=v
    allrows=np.ones_like(d["active"][:,ID])
    tables={}
    for j,t in enumerate(BENCH):
        table=tables[str(t)]=summaries(d,models,limits,(np.arange(len(ID))==j)[None])
        print(t,*[(n,round(table[n]["window_fused"]["auc"] or 0.,3),table[n]["window_fused"].get("f1")) for n in BINARY[:3]],flush=True)
    domains={}
    rival={}
    for name,k in (("pooled",allrows),("standard",(d["domain"]==0)[:,None]),("random",(d["domain"]==1)[:,None])):
        domains[name]=dict(mixed=summaries(d,models,limits,k),opposite=summaries(d,cross,{},k))
        rival[name]=dict(mixed=rivals(d,tr,models,k),opposite=rivals(d,tr,cross,k))
    predictions=OUT/"observations.npz"
    reduced={m:q for m,q in models.items() if m in ("vision","fused","window_fused","window_vision")}
    reduced.update(board=d["board"],side=d["side"],live=d["active"][:,ID])
    if not predictions.exists():
        np.savez_compressed(predictions,**reduced)
    with np.load(predictions,allow_pickle=False) as p:
        for m,q in reduced.items():
            checked(np.allclose(q,p[m],rtol=0.,atol=2.e-6),"Incorrect predictions")
    report=dict(source=metadata,obs=digest(predictions),bench=tables,domains=domains,
            compare=dict(t28=compare(d,models),all=compare(d,models,False)),rivals=rival,
            response=responses(d,models,r),results=outcomes(d,b,models,limits))
    save(OUT/"report.json",report)
    print(rival["pooled"]["mixed"]["event"]["fused"],flush=True)


if __name__=="__main__":
    main()
