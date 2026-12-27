"""Post-hoc GRU vs single-frame and ExtraTrees response challenge. No new action selection."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_data import OUT,ROOT,load,read,save,digest,checked,source_hashes
from strategy_v2.g8_transfer import fresh_labels
from strategy_v2.g8_confirm_report import load as confirmed,SEEDS
from strategy_v2.g8_gru import forecast,Recurrent
from strategy_v2.g8_report import binary
from strategy_v2.g8_score import paired
from strategy_v2.g8_inputs import decision
from strategy_v2.g8_live import predict,read_model
from strategy_v2.g6_report import paired_gain


def cmp(data,k,frames,state,cls,truth,own,dataset):
    b=data["board"][k]
    block=data["domain"][k]
    y=truth[k].astype(int)
    x,_,_=decision(frames[k],state[k])
    forest=predict(x,read_model(OUT/"rival.npz"))
    freq=read(OUT/"fit.json")
    q=forest[:,64:].reshape(len(x),4,3)[:,1]
    baseline=q[:,1]/q[:,:2].sum(1).clip(1.e-9)
    paired_errors=(baseline-y)**2
    prior=np.asarray(freq["response"])[1]
    rate=prior[1]/prior[:2].sum()
    rows={"forest_change":binary(y,baseline,rate,b,block)}
    for kind in ("snapshot","gru"):
        p=Recurrent(OUT/(kind+".npz")).p
        cmd,response,outcomes,touch,skill=forecast(frames[k],state[k],p)
        q=response[:,1]
        score=q[:,1]/q[:,:2].sum(1).clip(1.e-9)
        gain=outcomes[:,2]-outcomes[:,1]
        z=rows[kind]=dict(direction_top1=float((cmd[:,:,1].argmax(2)==cls[k]).mean()),
            change=binary(y,score,rate,b,block),change_minus_forest=paired_gain((score-y)**2-paired_errors,b,block),
            own_touch=binary(own[k].astype(float),touch[:,1,1],freq["prior"][0][1],b,block))
        if dataset=="test":
            sk=data["skill"][k][:,[0,2],1]
            sk=np.where(sk<0,12,sk)
            z["skill_top1"]=float((skill.argmax(2)==sk).mean())
            # A descriptive test on complete paired data only, never called on partial support.
            full=forecast(frames,state,p)[2]
            want=(full[:,2]-full[:,1]>.08)&data["mask"][:,0]
            z["fixed_008_posthoc"]=paired(data,2,want)
        else:
            z["predicted_net_on_existing_requests"]=float(gain.sum())
    return rows


def main():
    rec=read(OUT/"gru_fit.json")
    checked(rec["plan"]==digest(OUT/"gru_plan.json"),"Secondary plan changed")
    spec=read(OUT/"gru_plan.json")
    checked(spec["training"]==source_hashes("train"),"Training sources")
    for name,h in spec["code"].items():
        checked(digest(ROOT/name)==h,"Secondary code "+name)
    for s in ("snapshot","gru"):
        checked(rec[s]["hash"]==digest(OUT/(s+".npz")),"Secondary model")
    d=load("test")
    k=d["mask"][:,0]&(d["response"][:,1,1]<2)
    test=cmp(d,k,d["frames"][:,:3],d["state"],d["cmd"][:,[0,2],1],d["response"][:,1,1],
             d["labels"][:,0,0,1],"test")
    fresh=confirmed()
    values=[fresh_labels(tag) for tag in SEEDS]
    f={key:np.concatenate([v[key] for v in values]) for key in values[0]}
    k=f["both"]&fresh["keep"]&fresh["ask"]
    masked=cmp(fresh,k,f["x"],f["st"],f["cls"],f["changed"],f["own"],"confirm_requests")
    out=dict(archive=digest(OUT/"gru_fit.json"),test=test,confirm_requests=masked,source=digest(Path(__file__)))
    save(OUT/"gru_report.json",out)
    for name in ("snapshot","gru"):
        m=test[name]
        print(name,m["change"],m["change_minus_forest"],m["direction_top1"],m["skill_top1"],m["fixed_008_posthoc"]["primary"])
        print("limited confirmation on existing changes only",masked[name]["change"])
    return out


if __name__=="__main__":
    main()
