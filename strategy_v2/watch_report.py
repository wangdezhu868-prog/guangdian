"""Recompute the predictions, decisions, scores and paired statistics independently on CPU."""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from strategy_v2.watch_data import load,join,load_train
from strategy_v2.watch_arena import plan,LOCK,ARMS5,SECOND
from strategy_v2.watch_net import MODEL,NAMES,options
from strategy_v2.watch_metric import stats,predict_summary,estimate
from strategy_v2.watch_collect import OUT,ROOT,RIVALS,SETS,setup,read,save,digest
from strategy_v2.watch_rule import recommendations
from strategy_v2.end_live import Endpoint

def onnx(x,kind="gru"):
    model=MODEL/(kind+".onnx")
    assert digest(model)==read(MODEL/"fit.json")[kind+"_export"]["sha"]
    s=ort.InferenceSession(str(model),sess_options=options(),providers=["CPUExecutionProvider"])
    batches=[s.run(NAMES,{"x":x[i:i+96]}) for i in range(0,len(x),96)]
    return tuple(np.concatenate(b) for b in zip(*batches))

def reference(d):
    p,b,m,t,r=onnx(d["x"])
    veto,swing=recommendations(np,d["eligible"],d["stage"],d["fresh"],d["x"],p,b,t,r)
    return (p,b,m,t,r),veto,swing

def make_sample():
    d,train,val=load_train()
    x={k:a[val] for k,a in d.items()}
    pred,v,s=reference(x)
    ix=np.r_[np.where(x["eligible"])[0],np.where(~x["eligible"])[0][:10]]
    np.savez_compressed(MODEL/"sample.npz",x=x["x"][ix],phase=x["stage"][ix],fresh=x["fresh"][ix],
        eligible=x["eligible"][ix],veto=v[ix],swing=s[ix],**{k:a[ix] for k,a in zip(NAMES,pred)})
    summary=predict_summary(x,dict(gru=pred,single=onnx(x["x"],"single")),np.ones(len(s),bool))
    save(OUT/"validation.json",dict(rows=len(v),eligible=int(x["eligible"].sum()),sample=len(ix),
         sample_hash=digest(MODEL/"sample.npz"),pred=summary))
    print(len(v),len(ix),summary["gru"]["acc"],summary["single"]["acc"])

def check(tag):
    assert read(LOCK)==plan()
    manifest=read(OUT/tag/"manifest.json")
    assert manifest["extra"]==digest(LOCK) and manifest["arms"]==ARMS5
    seed,dr,n=SETS[tag]
    d=load(tag)
    z,veto,swing=reference(d)
    errors={k:float(abs(v-d["p_"+k]).max()) for k,v in zip(NAMES,z)}
    assert max(errors.values())<1.e-4,errors
    assert np.array_equal(veto,d["veto"]) and np.array_equal(swing,d["swing"])
    assert np.array_equal(swing,d["action"][:,4])
    assert np.array_equal(d["second_inputs"][:,418:421].argmax(1),swing)
    old=Endpoint(SECOND)
    action=np.zeros_like(swing)
    discrepancy=0
    assert not (d["second_eligible"]&(swing==0)).any()
    for i in range(len(action)):
        x=d["second_inputs"][i:i+1]
        prior=d["second_prior"][i:i+1]
        choice,_=old.infer(1,x,prior)
        action[i]=choice if d["second_eligible"][i] else 0
    assert np.array_equal(action,d["second_actions"])
    assert not ((action>0)&(swing==0)).any()
    p=OUT/(tag+"_gold.json");a=read(p)
    assert a["info"]==setup() and a["seed"]==seed+800000 and a["dr"]==dr and a["n"]==n
    assert a["policies"]==list(RIVALS) and a["source"]==digest(ROOT/"watch_gold.py")
    for h,sha in a["sha"].items():assert digest(ROOT.parent/h)==sha
    assert a["trial"]==digest(ROOT/"strategy_trials.py")
    m=2*n*len(RIVALS)
    g=a["result"];alive=np.array(g["valid"],bool)
    assert len(alive)==m and (d["role"][:m]<len(RIVALS)).all() and (d["role"][m:]>=len(RIVALS)).all()
    assert (np.asarray(g["health"])[alive]==0).all()
    who=np.asarray(g["winner"])
    assert np.isin(who[alive],[-1,0,1]).all()
    valid=d["ok"].copy()
    draw=d["outcome"]==1
    valid[:m]&=~draw[:m]|alive[:,None]
    won=d["outcome"]==2
    won[:m]|=draw[:m]&(who[:,None]==d["side"][:m,None])
    d.update(win=won,valid=valid)
    info=dict(manifest=digest(OUT/tag/"manifest.json"),gold=digest(p),raw=len(d["x"])*5,valid=int(d["ok"].sum()),
         gold_valid=int(alive.sum()),gold_draws=int(((who<0)&alive).sum()),seconds=manifest["seconds"],errors=errors,
         first_onnx=len(action),second_onnx=len(action),first_counts=np.bincount(swing,minlength=3).tolist(),
         second_counts=np.bincount(action,minlength=3).tolist(),second_enabled=int(d["second_eligible"].sum()))
    return d,info

def summary(d,measure):
    ext=d["role"]<len(RIVALS)
    all4=d["valid"][:,:4].all(1)
    entry=ext&d["eligible"]
    out=dict(primary=stats(d,entry),all_external=stats(d,ext,True),triggered=stats(d,entry,True),
             held=stats(d,entry&(d["veto"]==0)),selfplay=stats(d,~ext,True))
    if measure:
        cond=ext&all4
        testing={k:d["p_"+k] for k in NAMES}
        predictors=dict(gru=tuple(testing.values()),single=onnx(d["x"],"single"))
        out["predict"]=predict_summary(d,predictors,cond)
        out["trigger_prediction"]=predict_summary(d,predictors,cond&d["eligible"])
        y=d["status"][:,-1]
        lead=y==2
        old=(lead-d["x"][:,-1,12])**2
        new=(lead-predictors["gru"][0][:,2])**2
        single=(lead-predictors["single"][0][:,2])**2
        res=estimate(d["board"],dict(count=cond,all=cond,lead_vs_old=(new-old)*cond,lead_vs_last=(new-single)*cond))
        out["brier_differences_x100"]=res
        for j,k in enumerate(("raid","draw","recall"),1):
            out[k]=stats(d,entry&(d["option"][:,1]==j))
        out["selfplay_by_role"]={r:stats(d,d["role"]==i+len(RIVALS),True) for i,r in enumerate(("read","press"))}
    return out

def report():
    final=dict(plan=digest(LOCK),scripts={k:digest(ROOT/k) for k in ("watch_report.py","watch_metric.py")})
    a=[]
    for tag in ("verify","dr"):
        d,info=check(tag)
        final[tag]=dict(**info,**summary(d,False))
        a.append(d)
        print(tag,info["valid"],final[tag]["primary"]["n"],flush=True)
    data=join(*a)
    assert len(np.unique(data["board"]))==sum(SETS[k][2] for k in ("verify","dr"))
    final["both"]=summary(data,True)
    for key in ("primary","all_external","selfplay"):
        z=final["both"][key]
        print(key,z["n"],z["effect"]["veto_probe_win"],z["effect"]["probe_avg_win"])
    save(OUT/"audit.json",final)

if __name__=="__main__":
    if sys.argv[1:]==["sample"]:make_sample()
    elif sys.argv[1:]==["audit"]:report()
    else:raise ValueError("sample or audit")
