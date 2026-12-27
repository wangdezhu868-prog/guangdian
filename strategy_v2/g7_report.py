"""Independent CPU-only validation of G7 on unseen layouts. No fitting."""
import json
from pathlib import Path
import numpy as np
from strategy_v2.g7_data import OUT,ROOT,load,read,save,digest,checked,source_hashes
from strategy_v2.g7_live import predict,choose,load_params,split_response,TIMES,CMDS,CHANGED
from strategy_v2.g7_design import NAMES,SHAPE,RIVALS_,SEEDS,LAYOUTS
from strategy_v2.g3_report import compare


def check_fit():
    rec=read(OUT/"fit.json")
    checked(rec["sources"]==source_hashes("train"),"Training data changed")
    checked(rec["plan"]==digest(OUT/"selection.json"),"Selection plan changed")
    for k,v in read(OUT/"selection.json")["code"].items():
        checked(digest(ROOT/k)==v,"Changed "+k)
    for k,v in rec["hashes"].items():
        checked(digest(OUT/k)==v,"Changed "+k)
    tr=load("train")
    k=tr["eligible"]&tr["keep"]
    with np.load(OUT/"oof.npz",allow_pickle=False) as f:
        checked(np.array_equal(f["board"],tr["board"][k]),"OOF order")
        for row in rec["candidates"]:
            a=choose(f[row["method"]],tr["x"][k],row["limit"])
            y=tr["win"][k]
            risk=tr["risk"][k]
            changed=a>0
            idx=np.arange(len(a))
            checked(row["net"]==float(((y[idx,a]-y[:,:2].mean(1))*changed).sum()),"OOF score")
            checked(row["risk"]==float(((risk[idx,a]-risk[:,:2].mean(1))*changed).sum()),"OOF risk")
            checked(row["used"]==int(changed.sum()),"OOF count")
    best=max([r for r in rec["candidates"] if r["used"]>=20],key=lambda r:(r["net"],-r["risk"],-r["used"]))
    checked(rec["selected"]==best,"Selection")
    q=load_params("policy")
    checked(float(q["gate"])==best["limit"] and str(q["kind"])==best["method"],"Frozen policy")
    return rec,tr


def scored(d,action,tag):
    """Aggregate on identical complete groups. Apply PPO to ineligible or unchanged rows."""
    rows=np.arange(len(action))
    mask=action>0
    ref=0 if tag!="replay_ref" else 1
    base=d["win"][:,ref]
    win=np.where(mask,d["win"][rows,action],base)
    risk=np.where(mask,d["risk"][rows,action],d["risk"][:,ref])
    pending=np.where(mask,d["pending"][rows,action],d["pending"][:,ref])
    valid=d["keep"]
    chosen=valid&mask
    shape=(2,*SHAPE)
    keep=valid.reshape(shape).all(3)
    checked(valid.sum()==2*keep.sum(),"Unequal color pairs")
    def delta(k,name="pure_wins"):
        if not k.any():
            return None
        return compare(name,base.reshape(shape),win.reshape(shape),k)
    risk_delta=compare("risk",d["risk"][:,ref].reshape(shape),risk.reshape(shape),keep)
    sub=valid&mask
    out=dict(n=int(valid.sum()),requests=int(chosen.sum()),request_counts=np.bincount(action[valid],minlength=4).tolist(),
             own_first_command_changed=int((chosen&d["changed"][rows,action]).sum()),wins=int(win[valid].sum()),
             losses=int((1.-pending-win)[valid].sum()),undecided=int(pending[valid].sum()),
             win_rate_pct=round(float(win[valid].mean()*100),3),risk_games=int(risk[valid].sum()),
             paired=delta(keep),risk_vs_ref=risk_delta,requested_before_after=[int(a[chosen].sum()) for a in (base,win)])
    for key,v in (("by_domain",d["domain"]),("by_rival",d["opponent"])):
        names=["main","dr"] if key=="by_domain" else RIVALS_
        out[key]={name:delta(keep&(v.reshape(shape)[...,0]==j)) for j,name in enumerate(names)}
    return out


def policy_results(d):
    p=load_params("policy")
    m=d["keep"]
    e=d["eligible"]
    gain=predict(d["x"],p)
    action=choose(gain,d["x"],float(p["gate"]))
    checked(not action[~e].any(),"Intervention outside action set")
    baseline=np.zeros(len(m),int)
    arms={"ppo":baseline,"repeat":baseline+1,"escape":2*e.astype(int),"relane":3*e.astype(int),
          "selected":action,"replay_ref":action,"drift_on_requests":(action>0).astype(int)}
    stats={k:scored(d,a,k) for k,a in arms.items()}
    stats["raw_full"]={name:dict(wins=int(d["win"][m,i].sum()),risk=int(d["risk"][m,i].sum()),
             pending=int(d["pending"][m,i].sum())) for i,name in enumerate(NAMES)}
    stats["counts"]=dict(retained=int(m.sum()),alive=int((m&d["active"]).sum()),
                        eligible=int((m&e).sum()),layouts=int(len(np.unique(d["board"][m]))))
    x=d["frames"][:,-1]
    slow=x[:,2]<80.
    push=x[:,19]>.5
    near=x[:,15]<=455.
    selected=action>0
    stats["selected"]["expected_net_wins"]=round(float(gain[m&selected].max(1).sum()),4)
    stats["descriptive"]={}
    for key,sub in (("slow",slow),("slow_push",slow&push),("slow_near",slow&near),
              ("slow_push_near",slow&push&near),("slow_no_strip",slow&(x[:,5]==0.)),
              ("advancing",~slow),("side_target",x[:,26]>.5),("no_side_target",x[:,26]<.5)):
        k=m&e&sub
        stats["descriptive"][key]=dict(n=int(k.sum()),selected=int((selected&k).sum()),
            wins=d["win"][k].sum(0).astype(int).tolist(),selected_policy_wins=int(d["win"][np.arange(len(m)),action][k].sum()),
            risks=d["risk"][k].sum(0).astype(int).tolist())
    return stats,action,gain


def auc(y,q):
    p=q[y]
    n=q[~y]
    if not len(p) or not len(n):
        return None
    return round(float((p[:,None]>n).mean()+.5*(p[:,None]==n).mean()),5)


def metrics(y,q,prior):
    checked(np.allclose(q.sum(1),1.,atol=1.e-6),"Malformed probabilities")
    truth=np.eye(q.shape[-1])[y]
    def evaluate(s):
        return dict(accuracy=round(float((s.argmax(-1)==y).mean()),5),
                    brier=round(float(((truth-s)**2).sum(-1).mean()),5))
    return dict(n=len(y),model=evaluate(q),frequency=evaluate(np.broadcast_to(prior,q.shape)))


def response_results(d,rec,action):
    k=d["keep"]&d["eligible"]
    y=d["cmd"][k]
    z=d["response"][k]
    q,r=split_response(predict(d["x"][k],load_params("response")))
    cr=np.asarray(rec["prior_command"])
    rr=np.asarray(rec["prior_response"])
    out={}
    for j,tm in enumerate(TIMES):
        item=out[f"{tm:.2f}"]={}
        for i,name in enumerate(NAMES):
            res=item[name]=dict(command=metrics(y[:,i,j],q[:,i,j],cr[i,j]))
            living=y[:,i,j]<5
            live_prob=q[living,i,j,:5]
            res["live_command"]=metrics(y[living,i,j],live_prob/live_prob.sum(1,keepdims=True).clip(1.e-10),
                cr[i,j,:5]/cr[i,j,:5].sum())
            if i==0:
                continue
            target=z[:,i-1,j]
            prob=r[:,i-1,j]
            res["response"]=metrics(target,prob,rr[i-1,j])
            active=target<2
            different=target[active]==1
            score=prob[active,1]/prob[active,:2].sum(1).clip(1.e-10)
            prior=rr[i-1,j,1]/rr[i-1,j,:2].sum()
            delta=d["win"][k,i][active]-d["win"][k,0][active]
            both_skill=d["skill"][k][active]
            res["both_playing"]=dict(n=len(score),command_changed=int(different.sum()),
                 skill_changed=int((both_skill[:,0,j]!=both_skill[:,i,j]).sum()),
                 change_pct=round(float(different.mean()*100),3),auc=auc(different,score),
                 change_brier=round(float(((score-different)**2).mean()),6),
                 frequency_brier=round(float(((prior-different)**2).mean()),6),
                 net_if_changed=int(delta[different].sum()),net_if_same=int(delta[~different].sum()))
        chosen=action[k]
        idx=np.flatnonzero(chosen>0)
        if len(idx):
            v=y[idx,chosen[idx],j]
            u=y[idx,0,j]
            w=y[idx,1,j]
            ok=(u<5)&(v<5)&(w<5)
            item["requested"]=dict(n=len(idx),all_alive=int(ok.sum()),policy_different=int(((u!=v)&ok).sum()),
                                     repeat_different=int(((u!=w)&ok).sum()))
    return out


def main():
    rec,train=check_fit()
    test=load("test")
    checked(set(train["board"]).isdisjoint(set(test["board"])),"Training overlap")
    expanded={s+i for s in SEEDS.values() for i in range(LAYOUTS)}
    checked(len(expanded)==4*LAYOUTS,"Seed reuse")
    policy,action,gain=policy_results(test)
    results=dict(fit=digest(OUT/"fit.json"),source=digest(Path(__file__)),test=source_hashes("test"),
            selected=rec["selected"],policy=policy,response=response_results(test,rec,action),
            command_labels=list(CMDS),response_labels=list(CHANGED))
    predictions=OUT/"predictions.npz"
    if not predictions.exists():
        np.savez_compressed(predictions,action=action,gain=gain,board=test["board"],opponent=test["opponent"],side=test["side"])
    with np.load(predictions,allow_pickle=False) as f:
        checked(np.array_equal(f["action"],action) and np.allclose(f["gain"],gain),"Changed holdout predictions")
    results["predictions"]=digest(predictions)
    save(OUT/"report.json",results)
    print(policy["counts"])
    for key in ("ppo","repeat","escape","relane","selected","replay_ref"):
        s=policy[key]
        print(key,s["requests"],s["wins"],s["risk_games"],s["paired"])
    print("5.70",results["response"]["5.70"])
    return results


if __name__=="__main__":
    main()
