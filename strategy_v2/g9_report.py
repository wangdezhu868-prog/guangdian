"""Frozen policy evaluation, physical contact diagnostics and sensitivity analysis (CPU)."""
from pathlib import Path
import numpy as np
from strategy_v2.g9_data import OUT,ROOT,FT,STEPS,NAMES,load,digest,read,save,checked,source_hashes,plate_bits,commands
from strategy_v2.g9_live import OUTCOMES,choose,read_model,predict
from strategy_v2.g9_targets import stage,diagnostic,response
from strategy_v2.g8_inputs import decision
from strategy_v2.g8_score import paired
from strategy_v2.g6_report import paired_gain
from strategy_v2.g7_report import auc


def verify():
    f=read(OUT/"fit.json")
    s=read(OUT/"selection.json")
    checked(f["design"]==digest(OUT/"selection.json") and s["design"]==digest(OUT/"plan.json"),"Protocol")
    checked(f["train"]==source_hashes("train"),"Source files")
    for base,items in ((ROOT,s["code"]),(OUT,f["hashes"])):
        for name,h in items.items():
            checked(digest(base/name)==h,"Changed "+name)
    d=load("train")
    k=d["keep"]
    b=d["board"]
    w=d["win"]
    _,z=np.unique(b,return_inverse=True)
    for mode,prefix in (("fused",""),("vision","vision_")):
        summary=f["models"][mode]
        with np.load(OUT/(prefix+"oof.npz"),allow_pickle=False) as p:
            checked((p["board"]==b).all(),"OOF order")
            for row in summary["candidates"]:
                a=choose(p[row["kind"]],p["masks"],row["limit"])
                used=(a>0)&k
                y=(w[np.arange(len(k)),a]-w[:,:2].mean(1))*used
                total=np.bincount(z,weights=y)
                v=total.sum()-np.sqrt(len(total))*total.std(ddof=1)
                checked(row["net"]==y.sum() and row["requests"]==used.sum() and abs(row["se_adjusted"]-v)<1.e-8,"OOF selection")
        best=max((r for r in summary["candidates"] if r["requests"]>=32),key=lambda r:r["se_adjusted"])
        for name in ("early","late"):
            m=read_model(OUT/(prefix+name+".npz"))
            checked(best==summary["chosen"] and best["kind"]==str(m["kind"]) and best["limit"]==float(m["gate"]),"Winner")
    return f,d


def evaluate(d,bits,vision=False):
    pref="vision_" if vision else ""
    values=[]
    valid=[]
    for j,name in enumerate(("early","late")):
        x,m,_=stage(d,bits,j,not vision)
        model=read_model(OUT/(pref+name+".npz"))
        values.append(predict(x,model))
        valid.append(m)
    q=np.column_stack(values)
    mask=np.column_stack(valid)
    return choose(q,mask,float(model["gate"])),q,mask


def contrast(d,a,ref=0,pass_is_ref=True):
    data=dict(d)
    ids=np.arange(len(a))
    for k in ("win","pending","risk"):
        w=d[k]
        data[k]=np.column_stack([w[ids,ref],w[ids,a]])
    out=paired(data,1,a>0 if pass_is_ref else np.ones(len(a),bool))
    out["arms"]=np.bincount(a[d["keep"]],minlength=5).tolist()
    return out


def compare(d,bits,extras):
    fused,q,m=evaluate(d,bits)
    camera,vc,_=evaluate(d,bits,True)
    x,ok,_=decision(d["frames"][:,:3],d["state"][:,0])
    model=read_model(ROOT/"results"/"g8"/"gate.npz")
    gate=predict(x,model)[:,0]
    old=np.where(ok[:,0]&(gate>float(model["gate"]))&d["keep"]&d["active"][:,0,0],2,0)
    extras.update(action=fused,q=q,mask=m,vision=camera,vision_q=vc,g8=old)
    scores={name:contrast(d,np.full(len(q),i,int)) for i,name in enumerate(NAMES)}
    scores.update(fused=contrast(d,fused),vision=contrast(d,camera),g8=contrast(d,old),
          vs_vision=contrast(d,fused,camera,False),vs_g8=contrast(d,fused,old,False),
          vs_repeat_requested=contrast(d,fused,1),repeat_requested=contrast(d,np.where(fused>0,1,0)))
    scores["disagreement"]=int(((fused!=camera)&d["keep"]).sum())
    for k,v in scores.items():
        if isinstance(v,dict):
            print(k,v["wins"],v["risk"],v["arms"],v["primary"],flush=True)
    return scores


def binary(y,q):
    return dict(n=len(y),positive=int(y.sum()),auc=auc(y.astype(bool),q),
            brier=round(float(np.mean((q-y)**2)),6),tp=int(((q>=.5)&(y==1)).sum()),fp=int(((q>=.5)&(y==0)).sum()))


def contacts(d,bits,extras):
    out={}
    for j,t in enumerate(STEPS[:6]):
        x,y,k=diagnostic(d,bits,j)
        v,_,_=diagnostic(d,bits,j,False)
        a=predict(x,read_model(OUT/"diagnostic.npz"))
        c=predict(v,read_model(OUT/"vision_diagnostic.npz"))
        extras["pred_"+str(t)]=a
        extras["alive_"+str(t)]=k
        row=out["%.2f"%(t*.15)]={}
        def assess(i,z):
            w=y[z,i]
            e=(a[z,i]-w)**2-(c[z,i]-w)**2
            return dict(fused=binary(w,a[z,i]),vision=binary(w,c[z,i]),
                        delta=paired_gain(e,d["board"][k][z],d["domain"][k][z]))
        for i,n in enumerate(OUTCOMES):
            row[n]=assess(i,np.ones(len(y),bool))
        on=y[:,1]>0
        survives=(y[:,8:11].sum(1)==0)
        if on.any():
            row["advance_if_own"]=assess(5,on)
            row["advance_if_own_live"]=assess(5,on&survives)
        row["groups"]={}
        signal=bits[k,FT+4*j].any(-1)
        for name,z in (("all",np.ones(len(y),bool)),("own",on),("other_or_no_disc",~on),("own_and_signal",signal&on),
                       ("signal",signal),("carried",y[:,3]>0),("held_but_slow",y[:,4]>0),("no_signal",~signal)):
            w=d["win"][k][z]
            row["groups"][name]=dict(n=len(w),wins=w.sum(0).astype(int).tolist(),outcomes=y[z].sum(0).astype(int).tolist(),
                                       requested=int((extras["action"][k][z]>0).sum()))
    return out


def responses(d,tr,bits,extras):
    bt=plate_bits(tr["measured"])
    result={}
    for j,arms in enumerate(((2,),(3,4))):
        x,m,_=stage(d,bits,j)
        _,mt,_=stage(tr,bt,j)
        p=read_model(OUT/("response_%d.npz"%j))
        q=predict(x,p).reshape(len(x),len(arms),3)
        extras["response_"+str(j)]=q
        r=response(d,j)
        train=response(tr,j)
        slot=FT+4*j+4
        cmd=commands(d["rival_cmd"].transpose(1,0,2,3)[:,:,slot:slot+1],d["side"])[:,:,0].T
        for i,a in enumerate(arms):
            k=m[:,i]&(r[:,i]!=2)
            y=(r[k,i]==1).astype(float)
            t=mt[:,i]&(train[:,i]!=2)
            prior=(train[t,i]==1).mean()
            score=q[k,i,1]/q[k,i,:2].sum(1).clip(1.e-8)
            paired_live=k&d["active"][:,1,j+1]
            repeat=(cmd[:,0]!=cmd[:,1])
            result[NAMES[a]]=dict(eligible=int(m[:,i].sum()),change=binary(y,score),prior=float(prior),
                delta_vs_prior=paired_gain((score-y)**2-(prior-y)**2,d["board"][k],d["domain"][k]),
                repeat=dict(live=int(paired_live.sum()),different=int(repeat[paired_live].sum())))
    return result


def usage(d):
    src=d["bysource"]
    signs=d["physical"].any(-1)
    per_face=src[...,0]>0.
    checked((src>=0.).all(),"Negative pressure")
    checked((~per_face.any(-1)|signs).all(),"Contact contradiction")
    out=dict(disc_contacts=int(signs.sum()),loaded_disc_frames=int(per_face.any(-1).sum()))
    for j,kind in enumerate(("disc","rival","wall")):
        x=src[...,j]
        y=x[x>0.]
        out[kind]=dict(nonzero=int(len(y)),active_face=(x>=.06).sum((0,1)).tolist(),
           p10_p50_p90=np.percentile(y,[10,50,90]).round(4).tolist() if len(y) else [])
    out["delayed"]={}
    for j,t in enumerate(STEPS[:6]):
        i=FT+4*j-1
        q=src[:,i].sum(1)
        sel=plate_bits(d["measured"])[:,i+1].any(1)&d["keep"]&d["active"][:,0,j]
        out["delayed"][str(t)]=dict(n=int(sel.sum()),disc=int((q[sel,0]>0.).sum()),
            car=int((q[sel,1]>0.).sum()),wall=int((q[sel,2]>0.).sum()),only_disc=int(((q[sel,0]>0.)&(q[sel,1:].sum(1)==0.)).sum()))
    return out


def sensitivity(d,a):
    out={}
    for name,cfg in (("nominal",{}),("on_02",dict(on=.02)),("on_10",dict(on=.10)),("on_20",dict(on=.20)),
                     ("half_share",dict(scale=.5)),("delay_0",dict(delay=0)),("miss",dict(miss=.20)),
                     ("fault",dict(miss=.20,spurious=.03)),("zero",dict(scale=0.))):
        b=plate_bits(d["measured"],**cfg)
        q,_,_=evaluate(d,b)
        x,y,_=diagnostic(d,b,2)
        pred=predict(x,read_model(OUT/"diagnostic.npz"))
        out[name]=dict(changed=int((a!=q).sum()),requested=int((q>0).sum()),wins=int(d["win"][np.arange(len(q)),q][d["keep"]].sum()),
               own=binary(y[:,1],pred[:,1]),advanced=binary(y[:,3],pred[:,3]),next=binary(y[:,5],pred[:,5]))
    return out


def main():
    f,tr=verify()
    d=load("test")
    checked(set(d["board"]).isdisjoint(tr["board"]),"Training overlap")
    bits=plate_bits(d["measured"])
    extras=dict(board=d["board"],side=d["side"],opponent=d["opponent"],bits=bits)
    report=dict(fit=digest(OUT/"fit.json"),source=digest(Path(__file__)),hashes=source_hashes("test"),
          frozen_g8=digest(ROOT/"results"/"g8"/"gate.npz"),scores=compare(d,bits,extras),
          contact=contacts(d,bits,extras),response=responses(d,tr,bits,extras),
          physical=usage(d),sensitivity=sensitivity(d,extras["action"]))
    path=OUT/"predictions.npz"
    if not path.exists():
        np.savez_compressed(path,**extras)
    with np.load(path,allow_pickle=False) as f:
        for k,x in extras.items():
            checked(np.allclose(f[k],x),"Predictions "+k)
    report["predictions"]=digest(path)
    save(OUT/"report.json",report)


if __name__=="__main__":
    main()
