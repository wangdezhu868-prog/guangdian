"""Frozen comparison on matched trajectories. No training or access to hidden state during action selection."""
import os,sys
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2.stable294_trial import ROOT,LOCK,OUT,SETS,design,bind,digest,read,save
from strategy_v2.stable294_data import IN,OUTPUT,MODEL,labels,history
from strategy_v2.stable294_policy import Ensemble,KINDS,decide,goodness
from strategy_v2.stable294_metrics import study,quality,MAIN
from strategy_v2.pulse_data import join
from strategy_v2.both294_eval import choices,MODES_ALL
from strategy_v2.both294 import Both
from strategy_v2.reserve_backward import infer,select,restore,design as old_features
from strategy_v2.whole294_eval import light
from strategy_v2.reserve_report import motion
SEAL=OUT/"comparison.json"
NET_KEYS=("history","short")
def preset():
    assert read(LOCK)==design()
    for k in NET_KEYS:
        meta=read(MODEL/(k+".json"))
        assert meta["plan"]==digest(MODEL/"net.json") and meta["onnx"]==digest(MODEL/(k+".onnx"))
    return dict(protocol=digest(LOCK),nets={k:digest(MODEL/(k+".json")) for k in NET_KEYS},
            source={k:digest(ROOT/(k+".py")) for k in ("stable294_eval","stable294_metrics","whole294_eval","both294_eval","watch_metric")},
            methods=list(MODES_ALL)+KINDS+["selective","repeat"],targets=list(MAIN),
            rule="Primary both, planned secondary both_guard and safe_net. All old models frozen. Same PPO gold. See design. Quality computed on common eligible parents reached by safe_net.")
def build_predictions(d):
    plans=choices(d)
    plans.update(selective=np.zeros_like(plans["whole"]),repeat=np.full_like(plans["whole"],9))
    nets=[Ensemble(short=(k=="short")) for k in NET_KEYS]
    trees=Both()
    logs=[];actions=[]
    for stage in (0,1):
        late=bool(stage)
        arg,ok=history(d,late)
        outputs,short=[m.batch(arg,late) for m in nets]
        baseline=select(infer(old_features(arg),restore("late" if late else "greedy")),ok)
        acts=decide(outputs,baseline,ok,late)
        acts["old_window"]=decide(short,baseline,ok,late)["safe_net"]
        acts["whole"]=(baseline,None)
        acts["no_revision"]=acts["safe_net"]
        actions.append(acts)
        mean=lambda k:outputs[k].mean(1)
        dist=mean("response").reshape(len(ok),2,3,5,5).sum(-2)
        q=goodness(outputs,late)[0]["free_net"].mean(1)
        j=acts["safe_net"][0]
        trees_pred,_=trees.run(arg,late)
        ch=mean("movement")
        flow=ch.mean(2)*10. if late else ch.reshape(len(ok),9,4)*10.
        old_flow=np.stack([trees_pred[k] for k in ("own_out","own_in","rival_out","rival_in")],-1)
        now=arg["x"][:,-1,2:4]*np.array([3.,1.])
        extra=dict(intent=mean("intent"),short_intent=short["intent"].mean(1),prior=mean("prior"),
           short_prior=short["prior"].mean(1),observed=now,natural=mean("natural"),other=dist,
           prob_turn=mean("prob_turn"),short_turn=short["prob_turn"].mean(1),
           selected=j,net_flows=flow,tree_flows=old_flow,ready=ok,q=q,
           warning=mean("warning"),reward=mean("reward"),adverse=mean("loss_if_turned"))
        logs.append(extra)
    n=len(plans["whole"]);r=np.arange(n)
    for key in [*KINDS,"whole"]:
        first,future=actions[0][key];idx=3*r+first
        last=actions[1][key][0][idx]
        if key=="no_revision":last=np.where(logs[1]["ready"][idx],future,0)
        path=first*3+last
        if key=="whole":assert np.array_equal(path,plans["whole"])
        else:plans[key]=path
    assert set(plans)==set(read(SEAL)["methods"])
    z={"opening":actions[0]["safe_net"][1]}
    for late,k in enumerate(("mid","late")):
        idx=r if late==0 else 3*r+plans["safe_net"]//3
        q,valid=labels(d,bool(late))
        mask=np.repeat(d["role"]<8,3 if late else 1)&valid&logs[late]["ready"]
        f=q["flows"][:,:,0] if late else q["flows"].reshape(len(idx),9,4)
        extra=dict(**logs[late],eligible=mask,flows=f*10.,before=q["before"],where=q["where"],pairs=q["pairs"])
        z.update({k+"_"+name:u[idx] for name,u in extra.items()})
    return plans,z

def verify_rollout(d,proof):
    equal={}
    for key in ("x","tracks","stage","ready","act","cmd","mm","motion","points","regular","score","stop","velocity","final","settled","risk","health"):
        v=d[key];equal[key]=int((v[:,0]!=v[:,9]).reshape(len(v),-1).any(1).sum())
    proof["replay"]=equal
    proof["motion"]=motion(d)
    assert proof["motion"]["mismatch"]==0 and proof["motion"]["max_error"]==0.
    return proof
def evaluate(tag):
    assert preset()==read(SEAL)
    _,loader=bind()
    d,proof=loader.checked(tag)
    assert not set(d["board"])&set(read(MODEL/"fit.json")["boards"])
    proof=verify_rollout(d,proof)
    gold=read(OUT/(tag+"_gold.json"))["result"]
    r=np.arange(len(d["side"]));n=len(gold["winner"])
    d["gold_ok"]=np.r_[np.array(gold["valid"],bool),np.zeros(len(r)-n,bool)]
    d["gold_fouls"]=np.zeros((len(r),3),int)
    d["gold_fouls"][:n]=np.asarray(gold["foul_counts"],int)[r[:n],d["side"][:n]]
    plans,z=build_predictions(d)
    for k,a in plans.items():
        if k=="repeat":continue
        assert (d["mid_act"][r,a//3]==a//3).all() and (d["act"][r,a]==a%3).all()
    game=light(d)
    game.update(**{k:d[k] for k in ("board","role","side","gold","gold_fouls","gold_ok","first_option")},first=d["first_act"],
        fresh=z["late_ready"])
    fixture=examples(d,z,plans)
    raw=dict(seal=digest(SEAL),proof=proof,stats=study(game,plans),
         predictions={k:quality(z,k) for k in ("mid","late")})
    for key,data in (("choices",plans),("outcomes",game),("output",z),("fixture",fixture)):
        p=OUT/tag/(key+".npz");np.savez_compressed(p,**data);raw[key]=digest(p)
    save(OUT/tag/"results.json",raw)
    print(tag,raw["proof"]["replay"],raw["stats"]["both"]["changes"])
def examples(d,z,plans):
    choose=np.random.default_rng(3500)
    keep=np.sort(np.concatenate([choose.permutation(np.flatnonzero((d["side"]==i)&(plans["safe_net"]==j)))[:12] for i in (0,1) for j in range(9)]))
    parent=plans["safe_net"][keep]//3
    s={k:d[k][keep] for k in ("first_act","first_stage","first_fresh","side","tape","board","role")}
    for key,ix in (("mid_",np.zeros_like(parent)),("",parent*3)):
        for k in ("x","tracks","stage","ready"):s[key+k]=d[key+k][keep,ix]
    s.update({k:z[k][keep] for k in ("mid_intent","mid_prior","mid_q","late_intent","late_prior","late_q","opening")})
    s["path"]=plans["safe_net"][keep]
    return s
def final():
    assert preset()==read(SEAL)
    data={k:[] for k in ("choices","outcomes","output","fixture")}
    replay={}
    for tag in SETS:
        p=OUT/tag;record=read(p/"results.json")
        assert record["seal"]==digest(SEAL)
        replay[tag]=record["proof"]["replay"]
        for k in data:
            f=p/(k+".npz")
            assert digest(f)==record[k]
            with np.load(f) as h:data[k].append(dict(h))
    choices,game,z,fixture=[join(data[k]) for k in data]
    stats=study(game,choices,True)
    path=OUT/"sample.npz";np.savez_compressed(path,**fixture)
    stable=not any(sum(v.values()) for v in replay.values())
    result=dict(seal=digest(SEAL),sources={t:digest(OUT/t/"results.json") for t in SETS},
       sample=digest(path),replay=replay,stable=stable,stats=stats,predictions={k:quality(z,k) for k in ("mid","late")},
       passed=[k for k in MAIN if stable and stats[k]["criteria"]])
    save(OUT/"report.json",result)
    print("replay",stable,"passed",result["passed"])
    for k in MAIN:print(k,stats[k]["n"],stats[k]["changes"],stats[k]["simultaneous"])
if __name__=="__main__":
    task=sys.argv[1]
    if task=="lock":
        if SEAL.exists():raise FileExistsError(SEAL)
        save(SEAL,preset());print(digest(SEAL))
    elif task=="final":final()
    elif task in SETS:evaluate(task)
    else:raise ValueError(task)
