"""Audit and test the frozen 3.0s rule and contact heads. CPU only."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_data import OUT,ROOT,STEPS,FT,T,N,SEEDS,read,save,digest,checked,load,audit,source_hashes
from strategy_v2.g8_score import compare_all,paired
from strategy_v2.g8_live import predict,read_model,with_time,LABELS
from strategy_v2.g7_report import auc,metrics
from strategy_v2.g6_report import paired_gain


def verify():
    r=read(OUT/"fit.json")
    spec=read(OUT/"selection_v2.json")
    checked(r["spec"]==digest(OUT/"selection_v2.json") and spec["design"]==digest(OUT/"plan.json"),"Training design")
    checked(source_hashes("train")==r["source"],"Train data")
    for path,hashes in ((ROOT,spec["files"]),(OUT,r["hashes"])):
        for name,h in hashes.items():
            checked(digest(path/name)==h,"Changed "+name)
    d=load("train")
    k=d["mask"][:,0]
    win=d["win"][k]
    with np.load(OUT/"oof.npz",allow_pickle=False) as y:
        checked(np.array_equal(y["board"],d["board"][k]),"OOF order")
        for row in r["candidates"]:
            used=y[row["method"]]>row["threshold"]
            delta=(win[:,2]-win[:,:2].mean(1))*used
            _,b=np.unique(y["board"],return_inverse=True)
            byboard=np.bincount(b,weights=delta)
            score=float(byboard.sum()-np.sqrt(len(byboard))*byboard.std(ddof=1))
            checked(row["used"]==int(used.sum()) and row["oof_net"]==float(delta.sum()) and abs(row["score"]-score)<1.e-8,"OOF gains")
    best=max([entry for entry in r["candidates"] if entry["used"]>=32],key=lambda q:q["score"])
    gate=read_model(OUT/"gate.npz")
    checked(best==r["selected"] and best["method"]==str(gate["kind"]) and best["threshold"]==float(gate["gate"]),"Winner changed")
    return r,d


def sensors(d):
    contact=d["contact"]
    q=d["qpos"]
    x=q[:,:,:,:4].reshape(4,N,T,2,2)
    p=q[:,:,:,4:].reshape(4,N,T,32,3)[...,:2]
    gap=np.linalg.norm(np.maximum(abs(x[:,:,:,:,None]-p[:,:,:,None])-.147,0),axis=-1)-.0335
    observed=1000.*gap[contact&d["active"][:,:,:,None,None]]
    diff=np.linalg.norm(d["cmd"][:,:,FT:FT+8,0]-d["cmd"][0,:,FT:FT+8,0],axis=-1)
    return dict(samples=int(observed.size),p01_p50_p99_mm=np.percentile(observed,[1,50,99]).round(4).tolist(),
         max_positive_mm=float(observed.max()),velocity_diff_above_50mmps=(diff>.05).any(-1).sum(1).astype(int).tolist())


def binary(y,q,prior,b,domain):
    e=(q-y)**2
    e0=(prior-y)**2
    return dict(n=len(y),positives=int(y.sum()),auc=auc(y.astype(bool),q),brier=round(float(e.mean()),6),
          frequency_brier=round(float(e0.mean()),6),delta=paired_gain(e-e0,b,domain),
          threshold_0_5=dict(tp=int(((q>=.5)&(y==1)).sum()),fp=int(((q>=.5)&(y==0)).sum()),
                            fn=int(((q<.5)&(y==1)).sum()),tn=int(((q<.5)&(y==0)).sum())))


def diagnostic(d,rec):
    p=read_model(OUT/"touch.npz")
    result={}
    for j,t in enumerate(STEPS):
        m=d["active"][:,0,j]&d["keep"]
        y=np.column_stack([d["labels"][m,0,j],d["win"][m,0]])
        q=predict(with_time(d["frames"][m,j:j+3],t),p)
        item=result[f"{t*.15:.2f}"]={}
        for i,label in enumerate((*LABELS,"win")):
            item[label]=binary(y[:,i],q[:,i],rec["prior"][j][i],d["board"][m],d["domain"][m])
        actual=d["labels"][m,0,j]
        x=d["frames"][m,j+2]
        push=x[:,19]>.5
        slow=x[:,2]<80.
        paired=actual[:,2]
        carry=actual[:,3]
        active_near=x[:,15]<=455.
        item["groups"]={}
        for key,k in (("carried",carry),("same_but_slow",paired&~carry),("own_touch",actual[:,1]),
                      ("slow_push_near",slow&push&active_near),("pushing",push),("not_pushing",~push),
                      ("own_touch_invisible",actual[:,1]&(x[:,32]==0)),("no_touch",~actual[:,0])):
            item["groups"][key]=dict(n=int(k.sum()),wins=int(y[k,4].sum()),touch=int(actual[k,0].sum()),
                                     own_touch=int(actual[k,1].sum()),held=int(actual[k,2].sum()),carried=int(carry[k].sum()))
    return result


def rival(d,rec):
    p=read_model(OUT/"rival.npz")
    k=d["mask"][:,0]
    pred=predict(d["x"][k],p)
    cmd=pred[:,:64].reshape(len(pred),2,4,8)
    r=pred[:,64:].reshape(len(pred),4,3)
    result={}
    for j,t in enumerate((3.3,3.6,3.9,4.2)):
        item=result[f"{t:.2f}"]={}
        for i,arm in enumerate((0,2)):
            prior=np.asarray(rec["cmd"])[i,j]
            y=d["cmd"][k,arm,j]
            q=cmd[:,i,j]
            live=y<5
            item["ppo" if i==0 else "race"]=dict(all=metrics(y,q,prior),
                both_labels_live=metrics(y[live],q[live,:5]/q[live,:5].sum(1,keepdims=True).clip(1.e-10),prior[:5]/prior[:5].sum()))
        change=d["response"][k,1,j]
        v=change<2
        prior=np.asarray(rec["response"])[j]
        score=r[v,j,1]/r[v,j,:2].sum(1).clip(1.e-10)
        item["changed"]=binary(change[v],score,prior[1]/prior[:2].sum(),d["board"][k][v],d["domain"][k][v])
        underlying_skill=(d["skill"][k,0,j]!=d["skill"][k,2,j])[v]
        item["different_skill"]=int(underlying_skill.sum())
        item["different_both"]=int((underlying_skill&(change[v]==1)).sum())
        replay=d["response"][k,0,j]
        item["replay"]=dict(both_alive=int((replay<2).sum()),changed=int((replay==1).sum()))
    return result


def main():
    rec,tr=verify()
    d=load("test")
    checked(set(d["board"]).isdisjoint(tr["board"]),"Board overlap")
    gate=read_model(OUT/"gate.npz")
    gain=predict(d["x"],gate)[:,0]
    ask=d["mask"][:,0]&(gain>float(gate["gate"]))
    score=compare_all(d,ask,2,1,gain)
    score["hold"]=paired(d,3,d["keep"])
    score["by_contact"]={}
    for name,k in (("own_contact",d["labels"][:,0,0,1]),("any_contact",d["labels"][:,0,0,0]),
                   ("no_contact",~d["labels"][:,0,0,0])):
        ok=k&d["keep"]
        wins=d["win"][ok]
        score["by_contact"][name]=dict(n=int(ok.sum()),requested=int(ask[ok].sum()),original=int(wins[:,0].sum()),
                 all_race=int(wins[:,2].sum()),selected=int(np.where(ask[ok],wins[:,2],wins[:,0]).sum()))
    file=OUT/"predictions.npz"
    if not file.exists():
        np.savez_compressed(file,ask=ask,gain=gain,board=d["board"],side=d["side"],opp=d["opponent"])
    with np.load(file,allow_pickle=False) as f:
        checked(np.array_equal(f["ask"],ask) and np.allclose(f["gain"],gain),"Test predictions")
    physics={tag:sensors(audit(tag)[0]) for tag in SEEDS}
    report=dict(source=digest(Path(__file__)),scores=digest(ROOT/"g8_score.py"),fit=digest(OUT/"fit.json"),
         predictions=digest(file),test=source_hashes("test"),observations=physics,comparison=score,
         diagnostic=diagnostic(d,rec),rival=rival(d,rec))
    save(OUT/"report.json",report)
    return report


if __name__=="__main__":
    main()
