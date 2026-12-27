"""Secondary held-out analysis of executed skills and changes vs command-direction changes."""
from pathlib import Path
import numpy as np
from strategy_v2.g7_report import check_fit,metrics,auc
from strategy_v2.g7_data import OUT,ROOT,NAMES,load,checked,save,read,digest,source_hashes
from strategy_v2.g7_skill_data import labels
from strategy_v2.g7_intent import forecast,Intent,TIMES,SKILLS
from strategy_v2.g6_report import paired_gain


def grouped(y,p,q,b,d):
    stats=metrics(y,p,q)
    actual=np.eye(p.shape[-1])[y]
    stats["model_minus_prior_brier"]=paired_gain(((p-actual)**2-(q-actual)**2).sum(-1),b,d)
    return stats


def main():
    rec,tr=check_fit()
    info=read(OUT/"intent_fit.json")
    spec=read(OUT/"intent_plan.json")
    checked(info["hash"]==digest(OUT/"intent.npz") and info["spec"]==digest(OUT/"intent_plan.json"),"Weights")
    checked(spec["source"]==source_hashes("train") and spec["base_route"]==digest(OUT/"fit.json"),"Training sources")
    for file,h in spec["code"].items():
        checked(digest(ROOT/file)==h,"Changed forecast code")
    d=load("test")
    checked(set(d["board"]).isdisjoint(set(tr["board"])),"Test overlap")
    k=d["keep"]&d["eligible"]
    b=d["board"][k]
    domain=d["domain"][k]
    y,future,z=labels(d,"test")
    p,probs,r=forecast(d["frames"][k],Intent().params)
    base=np.asarray(info["prior"])
    q=base[1:].reshape(4,4,14)
    comp=np.asarray(info["delta_prior"])
    out=dict(model=digest(OUT/"intent_fit.json"),base=digest(OUT/"fit.json"),holdout=source_hashes("test"),
        code=digest(Path(__file__)),classes=list(SKILLS),n=len(y),current=grouped(y,p,base[0],b,domain),
        current_counts=np.bincount(y,minlength=14).tolist(),current_top2=round(float((np.argsort(p,1)[:,-2:]==y[:,None]).any(1).mean()),5))
    confusion=np.zeros((14,14),int)
    np.add.at(confusion,(y,p.argmax(1)),1)
    out["confusion"]=confusion.tolist()
    for j,t in enumerate(TIMES):
        group=out[f"{t:.2f}"]={}
        for i,name in enumerate(NAMES):
            a=future[:,i,j]
            alive=a<13
            v=probs[:,i,j]
            live_p=v[alive,:13]
            live_p=live_p/live_p.sum(1,keepdims=True).clip(1.e-10)
            live_q=q[i,j,:13]/q[i,j,:13].sum()
            row=group[name]=dict(full=grouped(a,v,q[i,j],b,domain),
                live=grouped(a[alive],live_p,live_q,b[alive],domain[alive]),
                live_persistence_accuracy=round(float((y[alive]==a[alive]).mean()),5))
            if i==0:
                continue
            target=z[:,i-1,j]
            pred=r[:,i-1,j]
            row["change"]=grouped(target,pred,comp[i-1,j],b,domain)
            both=target!=2
            truth=target[both]==1
            score=pred[both,1]/pred[both,:2].sum(1).clip(1.e-10)
            prior=comp[i-1,j,1]/comp[i-1,j,:2].sum()
            c=d["response"][k,i-1,j][both]
            checked((c<2).all(),"Ended command")
            actual_change=c==1
            joint=np.zeros((2,2),int)
            np.add.at(joint,(actual_change.astype(int),truth.astype(int)),1)
            diff=(score-truth)**2-(prior-truth)**2
            row["both_playing"]=dict(n=len(truth),skill_changed=int(truth.sum()),
                command_changed=int(actual_change.sum()),joint_command_skill=joint.tolist(),
                changed_auc=auc(truth,score),change_brier=round(float(((score-truth)**2).mean()),6),
                prior_brier=round(float(((prior-truth)**2).mean()),6),
                model_minus_prior=paired_gain(diff,b[both],domain[both]))
    save(OUT/"intent_report.json",out)
    print("Current",out["current"])
    print("Next",out["5.70"]["ppo"]["live"])
    print({k:v["both_playing"] for k,v in out["5.70"].items() if k!="ppo"})
    return out


if __name__=="__main__":
    main()
