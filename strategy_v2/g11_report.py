"""Paired all-start analysis. Do not fit, update or promote weights here."""
from pathlib import Path
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,digest,read,save,checked,source_hashes,design
from strategy_v2.g11_data import batches,readings
from strategy_v2.g11_policy import Sensors,MODES,read_model,predict,route
from strategy_v2.g11_audit import evaluation
from strategy_v2.g8_score import paired


def verify():
    record=read(OUT/"fit.json")
    plan=read(OUT/"training.json")
    checked(record["plan"]==digest(OUT/"training.json") and plan["data"]==design(),"Training configuration")
    checked(plan["archive"]==[source_hashes(z) for z in ("train","test")],"Development archive")
    for root,files in ((ROOT,plan["source"]),(OUT.parent/"g10",plan["g10"])):
        for file,h in files.items():
            checked(digest(root/file)==h,"Changed "+file)
    checked(digest(OUT.parent/"g8"/"gate.npz")==plan["g8"],"G8 baseline")
    for name,v in record["models"].items():
        checked(digest(OUT/(name+".npz"))==v["sha256"],"Changed "+name)
    checked(digest(OUT/"oof.npz")==record["oof"],"OOF mismatch")


def decisions(d,mode,bits=None):
    sets=batches(d,Sensors(),mode,bits)
    scores=np.column_stack([predict(x[0],read_model(OUT/(mode+"_"+str(t)+".npz")))[:,0]
                            for x,t in zip(sets,(20,24))])
    legal=np.stack([x[1] for x in sets],1)
    held=np.stack([x[2] for x in sets],1)
    act=route(scores,legal,held)
    return dict(action=act,adv=scores,legal=legal,held=held,fast=np.stack([x[3] for x in sets],1),
       contact=np.stack([x[4] for x in sets],1),last_features=np.stack([x[0][:,-6:] for x in sets],1))


def compare(d,a,ref=0,requested=False):
    z=dict(d)
    idx=np.arange(len(a))
    for key in ("win","risk","pending"):
        value=d[key]
        z[key]=np.column_stack([value[idx,ref],value[idx,a]])
    result=paired(z,1,a!=0 if requested else a!=ref)
    result["actions"]=np.bincount(a[d["keep"]],minlength=4).tolist()
    return result


def main():
    verify()
    d,proof=evaluation()
    rec={k:decisions(d,k) for k in MODES}
    x=rec["fused"]
    a=x["action"]
    alts={k:z["action"] for k,z in rec.items()}
    alts.update(ppo=np.zeros_like(a),repeat=np.ones_like(a),g8=np.where(d["g8"],2,0),
        always_early=np.full_like(a,2),always_late=np.full_like(a,3),
        early_only=np.where(a==2,2,0),late_only=np.where(a==3,3,0),
        ungated=route(x["adv"],x["legal"],np.zeros_like(x["held"])))
    contrasts={k:compare(d,z) for k,z in alts.items()}
    contrasts.update(vs_repeat_requested=compare(d,a,1,True),
         repeat_requested=compare(d,np.where(a>0,1,0)),
         vs_vision=compare(d,a,alts["vision"]),vs_no_forecast=compare(d,a,alts["no_forecast"]),
         vs_g8=compare(d,a,alts["g8"]))
    for k,v in contrasts.items():
        print(k,v["wins"],v["risk"],v["actions"],v["primary"],flush=True)
    p=contrasts["fused"]
    passes=bool(p["primary"]["ci_pp"][0]>0 and all(v["gain"]>0 for v in p["domains"].values()) and
                p["risky"]["gain"]<=0 and contrasts["vs_repeat_requested"]["primary"]["gain"]>=0)
    samples=dict(board=d["board"],side=d["side"],opponent=d["opponent"],**alts,
                 **{k:v for k,v in x.items() if k!="action"})
    output=OUT/"predictions.npz"
    if not output.exists():
        np.savez_compressed(output,**samples)
    with np.load(output,allow_pickle=False) as z:
        for name,value in samples.items():
            checked(np.allclose(z[name],value,rtol=0.,atol=1.e-7),"Mismatched "+name)
    report=dict(source=digest(Path(__file__)),audit=digest(ROOT/"g11_audit.py"),fit=digest(OUT/"fit.json"),
       predictions=digest(output),proof=proof,comparisons=contrasts,eligible_for_review=passes)
    save(OUT/"report.json",report)


if __name__=="__main__":
    main()
