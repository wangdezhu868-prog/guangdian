"""Post-hoc CPU audit of frozen adaptive forecasts. No fitting or simulator.

Run python -m strategy_v2.adapt_explain from the project root.
Both networks forecast under the base intervention. Score the same forecasts
against the actual continuation of read, a different operational question.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from strategy_v2.mind_features import ACTIONS,DIRECTIONS,HISTORY,HORIZONS
from strategy_v2.mind_net import labels,cls

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"adapt"
OLD=ROOT/"results"/"mind"/"model"
MODEL=OUT/"model"
TAGS=("normal","random")
SEED=91377
DRAWS=16384


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok,why):
    if not ok: raise ValueError(why)


def engine(path):
    opt=ort.SessionOptions()
    opt.inter_op_num_threads=opt.intra_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])


def inputs():
    route=read(MODEL/"route.json")
    fit=read(MODEL/"fit.json")
    blind=read(MODEL/"holdout.json")
    legacy=read(OLD/"fit.json")["sha256"]
    files=[Path(__file__),ROOT/"mind_net.py",ROOT/"mind_features.py",ROOT/"adapt_collect.py",
           ROOT/"adapt_plan.py",ROOT/"adapt_net.py",ROOT/"adapt_eval.py",OLD/"opponent.onnx",
           OLD/"fit.json",MODEL/"adapt.onnx",MODEL/"route.json",MODEL/"fit.json",MODEL/"holdout.json"]
    for tag in TAGS: files.extend([OUT/tag/"data.pt",OUT/tag/"manifest.json"])
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    require(legacy["opponent.onnx"]==digest(OLD/"opponent.onnx"),"legacy ONNX")
    for name in ("mind_net.py","mind_features.py"):
        require(legacy[name]==digest(ROOT/name),name)
    require(blind["policy_hash"]==digest(MODEL/"route.json"),"route mismatch")
    require(fit["onnx"]==route["onnx"]==digest(MODEL/"adapt.onnx"),"adaptive ONNX")
    require(fit["code"]==digest(ROOT/"adapt_net.py"),"trained code")
    require(blind["source"]==digest(ROOT/"adapt_eval.py"),"held-out code")
    return route,fit,blind,hashes


def replay(tag,old,new,route,fit):
    folder=OUT/tag
    meta=read(folder/"manifest.json")
    require(meta["collector"]==digest(ROOT/"adapt_collect.py"),"collector changed")
    require(fit["inputs"][tag]==meta["sha_data"]==digest(folder/"data.pt"),"data changed")
    require(meta["arms"]==list(ACTIONS) and meta["horizons"]==list(HORIZONS),"action order")
    require(meta["pairs"]==[["read",r] for r in route["roles"]],"prefix is not read")
    data=torch.load(folder/"data.pt",map_location="cpu",weights_only=True)
    ix=(data["board"]-meta["seed"])%8==7
    ticks=data["tick"].tolist()
    require(ticks==meta["times"] and all(t%2==0 for t in ticks),"tick mismatch")
    tape=data["tape"][ix].numpy()
    history=data["history"][ix].numpy()
    n,k=history.shape[:2]
    # Feed every macro step in chronological order. Each episode starts with
    # a zero recurrent state. Only features available at the current step enter.
    values=[]
    old_rows=[]; new_rows=[]; style_rows=[]
    payoff=np.array(route["payoff"],np.float32)
    for i,episode in enumerate(tape):
        h=np.zeros((2,1,64),np.float32)
        c=h.copy()
        window=np.zeros((1,HISTORY,32),np.float32)
        for j,x in enumerate(episode):
            window=np.roll(window,-1,axis=1)
            window[0,-1]=x
            p=old.run(["pred"],{"history":window})[0]
            style,q,h,c=new.run(None,dict(frame=x[None],h=h,c=c,prior=p))
            if j*.30>=20.:
                values.append(float((style[0]*payoff).sum()))
            if 2*j in ticks:
                require(np.array_equal(window[0],history[i,ticks.index(2*j)]),"misaligned prefix")
                old_rows.append(p[0])
                new_rows.append(q[0])
                style_rows.append(style[0])
    require(len(old_rows)==n*k and np.all(np.isfinite(values)),"replay failed")
    # Labels enter after all predictions. These are requested commands in our
    # attacking frame, not measured velocities and not the hidden intent.
    fields={key:data[key][ix].flatten(0,1) for key in ("history","initial","outcome","valid")}
    label,ok=labels(fields)
    require(bool(ok.all()),"incomplete branches require re-masking the comparisons")
    factual=[]
    for t in ticks:
        group=[]
        for horizon in HORIZONS:
            end=t+horizon
            require(end<=data["commands"].shape[1],"truncated command window")
            require(bool(data["good"][ix,t//2:end//2].all()),"invalid unbranched episode")
            group.append(cls(data["commands"][ix,end-6:end].mean(1)))
        factual.append(torch.stack(group,-1))
    return dict(board=np.repeat(data["board"][ix].numpy(),k),
                role=np.repeat(data["role"][ix].numpy(),k),
                domain=np.repeat(tag,n*k),frame=history[:,:,-1].reshape(n*k,-1),
                actual=torch.stack(factual,1).reshape(n*k,-1).numpy(),
                inertial=cls(fields["history"][:,-1,4:6]*.90).numpy(),
                label=label.numpy(),old=np.array(old_rows),new=np.array(new_rows),
                style=np.array(style_rows),post20=np.array(values))


def score(mask,truth,pred):
    n=int(mask.sum())
    return dict(n=n,hits={k:int((x[mask]==truth[mask]).sum()) for k,x in pred.items()},
                accuracy={k:float((x[mask]==truth[mask]).mean()) for k,x in pred.items()})


def paired(board,domain,correct):
    # A board carries all its controllers, colors and times together.
    rng=np.random.default_rng(SEED)
    boot=0
    records=[]
    for name in TAGS:
        ids=np.unique(board[domain==name])
        stats=[]
        for key in ids:
            ix=(board==key)&(domain==name)
            a=[int(correct[k][ix].sum()) for k in ("new","old","inertia")]
            row=[int(ix.sum()),a[0]-a[1],a[0]-a[2]]
            stats.append(row)
            records.append(dict(board=int(key),domain=name,n=row[0],new_minus_old=row[1],
                                new_minus_inertia=row[2]))
        boot=boot+np.asarray(stats)[rng.integers(len(ids),size=(DRAWS,len(ids)))].sum(1)
    result={"boards":records}
    for i,name in enumerate(("old","inertia"),1):
        result["new_minus_"+name]=dict(
            pp=100.*float(correct["new"].mean()-correct[name].mean()),
            ci95_pp=np.percentile(100.*boot[:,i]/boot[:,0],[2.5,97.5]).tolist(),
            better=int((correct["new"]&~correct[name]).sum()),
            worse=int((~correct["new"]&correct[name]).sum()))
    return result


def effect(q,y,mask,j,floor):
    # Draw predicts leaving, recall predicts returning. Joint-only contrasts
    # should agree with the corresponding marginal differences if coherent.
    pred_base=q[:,0]
    q=q[mask,2+j,1]
    arm=y[mask,2+j,1,12-j]
    base=y[mask,0,1,12-j]
    marginal=q[:,6+j]-pred_base[mask,1,6+j]
    direct=q[:,8+j]-q[:,10+j]
    yes=direct>floor
    return dict(n=len(direct),floor=float(floor),
        sign_disagrees=int(((direct>0)!=(marginal>0)).sum()),
        positive_joint_nonpositive_marginal=int(((direct>0)&(marginal<=0)).sum()),
        negative_or_zero_joint_positive_marginal=int(((direct<=0)&(marginal>0)).sum()),
        joint_abs_below_001=int((np.abs(direct)<.001).sum()),
        joint_abs_below_01=int((np.abs(direct)<.01).sum()),
        mean_abs_gap=float(np.abs(direct-marginal).mean()),max_abs_gap=float(np.abs(direct-marginal).max()),
        above_floor=int(yes.sum()),arm_only=int((arm[yes]*(1.-base[yes])).sum()),
        base_only=int((base[yes]*(1.-arm[yes])).sum()),net=int((arm[yes]-base[yes]).sum()))


def gate(v):
    return dict(n=len(v),gain=int((v>=0).sum()),read=int((v<0).sum()),
                min=float(v.min()),median=float(np.median(v)),max=float(v.max()))


@torch.no_grad()
def explain():
    torch.set_num_threads(1)
    route,fit,prior,hashes=inputs()
    old=engine(OLD/"opponent.onnx")
    new=engine(MODEL/"adapt.onnx")
    parts=[replay(k,old,new,route,fit) for k in TAGS]
    d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    x=d["frame"]; y=d["label"]; q=d["new"]
    require(len(x)==prior["n"] and len(np.unique(d["board"]))==prior["boards"],"holdout set")
    require(all(np.isfinite(v).all() for k,v in d.items() if k!="domain"),"nonfinite")
    mode=np.rint(x[:,9]*10).astype(int)
    report=dict(scope="Post-hoc paired replay, split 7, fixed known controllers, no retraining.",
        note="Same base-head predictions scored against forced base and actual read continuation. No win attribution.",
        direction="Class of rival requested mean velocity over last six 150 ms ticks of each horizon.",
        names=list(DIRECTIONS),n=len(x),boards=prior["boards"],provider="CPUExecutionProvider",
        boot=dict(draws=DRAWS,seed=SEED,unit="board",strata=list(TAGS),warning="Only four boards per stratum."),
        inputs=hashes,horizons={},switch=dict(
             paired_prefixes=gate((d["style"]*np.array(route["payoff"],np.float32)).sum(1)),
             all_recorded_macro_steps_after_20s=gate(d["post20"]),
             note="Sign of the style payoff on read histories, not observed switches or win effects."),
        role_accuracy=float((d["style"].argmax(-1)==d["role"]).mean()))
    for i,horizon in enumerate(HORIZONS):
        actual=d["actual"][:,i]
        forced=y[:,0,i,:5].argmax(-1)
        repeated=y[:,-1,i,:5].argmax(-1)
        pred=dict(old=d["old"][:,0,i,:5].argmax(-1),new=q[:,0,i,:5].argmax(-1),inertia=d["inertial"])
        all_rows=np.ones(len(x),bool)
        result=report["horizons"][str(round(horizon*.15,1))]=dict(
            command_window_s=[round((horizon-6)*.15,2),round(horizon*.15,2)],
            forced_base=score(all_rows,forced,pred),actual_read=score(all_rows,actual,pred),
            actual_read_paired=paired(d["board"],d["domain"],{k:x==actual for k,x in pred.items()}),
            label_disagreement={})
        original={"old":prior["previous"]["natural_accuracy"][i],
                  "new":prior["calibrated"]["natural_accuracy"][i],"inertia":prior["persistence"][i]}
        result["onnx_minus_published_base_hits"]={k:result["forced_base"]["hits"][k]-round(len(x)*original[k])
                                                for k in original}
        for key,mask in (("all",all_rows),("previous_free_or_hold",mode<=1),("previous_other",mode>1)):
            result["label_disagreement"][key]=dict(n=int(mask.sum()),
                actual_vs_base=int((actual[mask]!=forced[mask]).sum()),
                repeat_vs_base=int((repeated[mask]!=forced[mask]).sum()))
    masks=((x[:,2]*3000.>=2080.)&(np.abs(x[:,3]*1000.)<580.),x[:,2]*3000.<1640.)
    report["response_contrasts"]={key:effect(q,y,masks[j],j,route["floor"][j])
                                  for j,key in enumerate(("draw","recall"))}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT/"explain.json")
    path=parser.parse_args().out
    out=explain()
    data=json.dumps(out,indent=2,allow_nan=False)+"\n"
    if path.exists():
        require(read(path)==out,"destination differs, choose --out NEW_PATH")
    else:
        with path.open("x",encoding="utf8") as f: f.write(data)
    print(json.dumps(out["horizons"]["3.0"],indent=2))
    print(out["switch"],out["response_contrasts"])
