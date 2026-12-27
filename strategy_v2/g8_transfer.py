"""Second holdout forecast check and pooled, domain-preserving paired audit."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_data import OUT,N,STEPS,FT,T,load,commands,read,save,digest,checked
from strategy_v2.g8_confirm import CONF,SEEDS
from strategy_v2.g8_confirm_report import load as fresh
from strategy_v2.g8_score import paired
from strategy_v2.g8_live import predict,with_time,read_model,LABELS
from strategy_v2.g8_report import binary


def fresh_labels(tag):
    with np.load(CONF/(tag+".npz"),allow_pickle=False) as z:
        rows=np.arange(N)
        side=rows%2
        touch=z["contact"][0,rows,FT,side]
        own=touch&(z["colors"]==1+side[:,None])
        vel=z["cmd"][:2,:,FT+4:FT+5,1]
        cls=commands(vel,side)[:,:,0]
        return dict(x=z["frames"][0],st=z["state"][0],any_touch=touch.any(1),own=own.any(1),
           both=z["active"][:2,:,FT+4].all(0),changed=cls[0]!=cls[1],cls=cls.T,
           skills=z["skills"][:2,:,FT+4,1].T,active=z["active"][0,:,FT])


def confirmation(q):
    from strategy_v2.g8_inputs import decision
    rows=[fresh_labels(tag) for tag in SEEDS]
    f={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    valid=f["active"]&q["keep"]
    b=q["board"]
    block=q["domain"]
    p=predict(with_time(f["x"],20),read_model(OUT/"touch.npz"))
    prior=read(OUT/"fit.json")
    metrics={}
    for j,y in enumerate((f["any_touch"],f["own"])):
        metrics[LABELS[j]]=binary(y[valid].astype(float),p[valid,j],prior["prior"][0][j],b[valid],block[valid])
        metrics[LABELS[j]]["triggered"]=int((y&q["ask"]&valid).sum())
    k=valid&q["ask"]&f["both"]
    x,_,_=decision(f["x"],f["st"])
    pp=predict(x,read_model(OUT/"rival.npz"))[:,64:].reshape(len(x),4,3)[:,1]
    score=pp[:,1]/pp[:,:2].sum(1).clip(1.e-9)
    ref=np.asarray(prior["response"])[1]
    metrics["selected_rival_change_3_60"]=binary(f["changed"][k].astype(float),score[k],ref[1]/ref[:2].sum(),b[k],block[k])
    metrics["selected_rival_change_3_60"]["skill_change"]=int((f["skills"][k,0]!=f["skills"][k,1]).sum())
    metrics["selected_rival_change_3_60"]["both_changes"]=int(((f["skills"][k,0]!=f["skills"][k,1])&f["changed"][k]).sum())
    return metrics


def main():
    fresh_report=read(CONF/"report.json")
    checked(len(fresh_report["batches"])==2,"Need both additional domains")
    a=load("test")
    b=fresh()
    tr=load("train")
    checked(set(a["board"]).isdisjoint(b["board"]) and set(tr["board"]).isdisjoint(b["board"]),"Overlap")
    with np.load(OUT/"predictions.npz",allow_pickle=False) as z:
        ask=np.concatenate([z["ask"],b["ask"]])
        gain=np.concatenate([z["gain"],b["gain"]])
    d={k:np.concatenate([a[k],b[k]]) for k in ("keep","opponent","domain","board")}
    # First trial order PPO/repeat/race/hold; live confirmation PPO/model/repeat.
    for k in ("win","risk","pending"):
        d[k]=np.concatenate([a[k][:,[0,2,1]],b[k]])
    # The all-race arm and live-gated arm differ. On the shared requests and controls
    # only, both experiments executed exactly the same action.
    allrows=np.ones(len(ask),bool)
    r=dict(ppo=paired(d,0,~allrows),replay=paired(d,2,allrows),selected=paired(d,1,ask),
           reference_replay=paired(d,1,ask,ref=2),replay_if_requested=paired(d,2,ask))
    r["expected_gain"]=round(float(gain[ask&d["keep"]].sum()),4)
    for key in ("ppo","replay","selected","reference_replay"):
        print(key,r[key]["wins"],r[key]["risk"],r[key]["primary"])
    r.update(secondary_only=True,initial=digest(OUT/"report.json"),independent=digest(CONF/"report.json"),
        source=digest(Path(__file__)),verification=confirmation(b))
    save(OUT/"transfer.json",r)
    print(r["verification"])
    return r


if __name__=="__main__":
    main()
