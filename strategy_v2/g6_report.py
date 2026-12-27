"""CPU evaluation. Retrospective, grouped by layout, PPO slot as the primary cohort."""
import os
os.environ.update(OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="3",MKL_NUM_THREADS="3",CUDA_VISIBLE_DEVICES="")
import numpy as np
from strategy_v2.g6_data import ROOT,ARCH,OUT,HEADS,DIMS,THRESHOLD,CLOCK,plan,load,read,digest,checked,save
from strategy_v2.g6_live import params,inference,ENDS
from strategy_v2.g5_probe import forecast

NAMES=("motion","snapshot","gru")


def validate():
    record=read(OUT/"fit.json")
    checked(record["plan"]==digest(OUT/"plan.json"),"Frozen plan")
    prior=read(OUT/"plan.json")
    expected=plan()
    checked(all(prior[key]==value for key,value in expected.items()),"Schedule or data changed")
    for base,group in ((ROOT,prior["code"]),(OUT,record["hashes"])):
        for name,h in group.items():
            checked(digest(base/name)==h,"Changed "+name)
    val=load("val")
    errors={}
    for name in NAMES:
        q=inference(val["x"],params(OUT/(name+".npz")))
        errors[name]=float(abs(np.load(OUT/(name+"_val.npy"))-q).max())
    train=load("train")
    oof=np.load(OUT/"oof.npy")
    for i in range(4):
        ids=train["block"]==i
        pred=inference(train["x"][ids],params(OUT/f"cross_{i}.npz"))
        errors[f"cross_{i}"]=float(abs(pred-oof[ids]).max())
    checked(max(errors.values())<2.e-6,"Portable mismatch")
    return errors,train,oof


def paired_gain(a,boards,blocks):
    """Two-sided paired percentile interval, resampling layout IDs within batch."""
    rng=np.random.default_rng(58966)
    draws=np.zeros((8192,2))
    for b in np.unique(blocks):
        k=blocks==b
        codes=boards[k]-boards[k].min()
        outcomes=np.stack([np.bincount(codes,weights=a[k]),np.bincount(codes)],1)
        draws+=outcomes[rng.integers(0,len(outcomes),(len(draws),len(outcomes)))].sum(1)
    draws=draws[draws[:,1]>0]
    return dict(mean=round(float(a.mean()),6),ci=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).round(6).tolist())


def metrics(y,qs,boards,blocks):
    total=len(y)
    if total==0:
        return None
    labels=np.eye(qs["gru"].shape[1])[y]
    errors={}
    out=dict(n=total,counts=labels.sum(0).astype(int).tolist(),models={})
    for name,q in qs.items():
        checked(q.shape==labels.shape and np.allclose(q.sum(1),1.,atol=1e-5),"Probability mismatch")
        hit=q.argmax(1)==y
        diff=((labels-q)**2).sum(1)
        errors[name]=diff
        out["models"][name]=dict(accuracy=round(float(hit.mean()),6),brier=round(float(diff.mean()),6),
            nll=round(float(-np.log(q[np.arange(total),y].clip(1.e-10)).mean()),6))
    out["gru_brier_minus"]={k:paired_gain(errors["gru"]-v,boards,blocks) for k,v in errors.items() if k!="gru"}
    return out


def comparison(data,probs,train,i,j):
    target=data["y"][:,i,j]
    valid=target>=0
    y=target[valid]
    z=train["y"][:,i,j]
    prior=np.bincount(z[z>=0],minlength=DIMS[j])
    q={"frequency":np.tile(prior/prior.sum(),(len(y),1))}
    for k,v in probs.items():
        q[k]=v[j][valid,i]
    if j==1 and i in (1,2):
        spec=read(ARCH/"probe.json")["models"][f"{CLOCK[i]:.2f}"]["full"]
        q["g5"]=forecast(data["x"][valid,i],spec)
    b=data["board"][valid]
    d=data["block"][valid]
    result=metrics(y,q,b,d)
    if j in (2,3):
        # Restrict retrospective diagnostics to next-visible/surviving cases.
        lo=3 if j==3 else 2
        sub=y>=lo
        trimmed={k:v[sub,lo:]/v[sub,lo:].sum(1,keepdims=True).clip(1e-10) for k,v in q.items()}
        result["conditional"]=metrics(y[sub]-lo,trimmed,b[sub],d[sub])
    if j==0:
        bins=result["bins"]=[]
        for a,u in ((0.,.3),(.3,.7),(.7,1.01)):
            pred=q["gru"][:,0]
            k=(pred>=a)&(pred<u)
            if k.any():
                bins.append(dict(lower=a,n=int(k.sum()),wins=int((y[k]==0).sum()),
                                 mean_p=round(float(pred[k].mean()),5)))
    return result


def action(data,probs):
    """Matched trajectories only. The action decision uses only baseline t0 observations."""
    w=(data["p"]==1).astype(int)
    gain=w[:,1]-w[:,0]
    decision=probs[4][:,0,0]-probs[0][:,0,0]
    eligible=data["eligible"]
    chosen=eligible&(decision>THRESHOLD)
    by=data["y"][:,0,3]
    ay=data["observed_alt"]
    out={}
    for method,k in (("all_eligible",eligible),("model",chosen)):
        selected=k&data["treated"]
        reveal=(by>=3)&(ay>=3)&k
        v=(data["risky"][:,1].astype(int)-data["risky"][:,0].astype(int))*k
        out[method]=dict(total=len(k),selected=int(k.sum()),supported=int(selected.sum()),
            requested_in_unsupported=int((k&~data["treated"]).sum()),
            net_wins_supported=int((gain*selected).sum()),net_risk_supported=int((v*selected).sum()),
            eligible_both_rival_visible=int(reveal.sum()),rival_direction_disagrees=int((reveal&(by!=ay)).sum()),
            visible_disagreement_rate=round(float((by[reveal]!=ay[reveal]).mean()),5) if reveal.any() else None,
            baseline_only_wins=int(((gain<0)&selected).sum()),direct_only_wins=int(((gain>0)&selected).sum()),
            mean_expected_gain_on_selected=round(float(decision[k].mean()),5) if k.any() else None)
        if k.sum() and (k&~data["treated"]).sum()==0:
            out[method]["offline_delta"]=paired_gain(gain*k,data["board"],data["block"])
    # Negative control: same PPO in both slots. Count drift on matched geometry.
    visible=(by>=3)&(ay>=3)
    out["paired_control"]=dict(observed_both=int(visible.sum()),
        rival_disagreements=int((visible&(by!=ay)).sum()),terminal_disagreements=int((data["p"][:,0]!=data["p"][:,1]).sum()))
    return out


def associations(data):
    result={}
    for i,t in enumerate(CLOCK):
        x=data["x"][:,i]
        y=data["y"][:,i]
        active=data["live"][:,i]
        advance=x[:,2]>=80.
        push=x[:,19]>.5
        near=(x[:,15]<=455.)&(x[:,11]>.5)
        band=x[:,5]>0.
        groups=result[f"{t:.2f}"]={}
        masks=dict(slow_push=push&~advance,advancing_push=push&advance,
                  slow_push_near=push&~advance&near,slow_push_clear=push&~advance&~near,
                  advancing_strip=advance&band,advancing_no_strip=advance&~band,
                  slow_strip=~advance&band,slow_no_strip=~advance&~band,
                  advancing_near=advance&near,advancing_clear=advance&~near)
        for key,k in masks.items():
            k=k&active
            vals=y[k,3]
            groups[key]=dict(n=int(k.sum()),final=np.bincount(y[k,0],minlength=3).tolist(),
                         next_rival=np.bincount(vals[vals>=0],minlength=6).tolist())
    return result


def evaluate(split,train):
    d=load(split)
    pred={k:np.split(inference(d["x"],params(OUT/(k+".npz"))),ENDS,axis=-1) for k in NAMES}
    slots={}
    for i,t in enumerate(CLOCK):
        slots[f"{t:.2f}"]={HEADS[j]:comparison(d,pred,train,i,j) for j in range(1 if i==3 else 4)}
    return dict(n=len(d["x"]),layouts=len(np.unique(d["board"])),slots=slots,groups=associations(d),
                action=action(d,pred["gru"]))


def run():
    errors,tr,oof=validate()
    test=evaluate("test",tr)
    repeat=evaluate("repeat",tr)
    report=dict(portable_max_errors=errors,fit=digest(OUT/"fit.json"),
        code={f:digest(ROOT/f) for f in ("g6_live.py","g6_report.py","g5_probe.py")},
        g5=digest(ARCH/"probe.json"),test=test,repeat=repeat,
        crossfit=action(tr,np.split(oof,ENDS,axis=-1)))
    save(OUT/"report.json",report)
    for name,r in (("test",test),("repeat",repeat)):
        print(name,r["n"],r["layouts"])
        for t,row in r["slots"].items():
            print(t,row["final"]["models"]["gru"],row["final"]["gru_brier_minus"]["snapshot"],
                  row.get("near",{}).get("gru_brier_minus",{}).get("g5"))
    print(report["crossfit"])


if __name__=="__main__":
    run()
