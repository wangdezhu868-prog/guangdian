"""Prospective, frozen 105 and 111 s selection. Other branches are never inputs to a decision."""
import os,sys
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2.fuse294_trial import ROOT,LOCK,OUT,SETS,design,bind,digest,read,save
from strategy_v2.fuse294_fields import NAMES,MODEL,FOLDER,history,targets,trajectories,Frozen,decide
from strategy_v2.fuse294_policy import plan,Residual,check
from strategy_v2.fuse294_metrics import study,quality,MAIN
from strategy_v2.pulse_data import join
from strategy_v2.whole294_eval import light
from strategy_v2.stable294_eval import verify_rollout
SEAL=OUT/"comparison.json"

def preset():
    assert read(LOCK)==design()
    for k in NAMES:
        meta=read(FOLDER/(k+".json"))
        assert meta["plan"]==digest(FOLDER/"plan.json") and meta["onnx"]==digest(FOLDER/(k+".onnx"))
    return dict(protocol=digest(LOCK),nets={k:digest(FOLDER/(k+".json")) for k in NAMES},
            plan=digest(FOLDER/"plan.json"),
            source={k:digest(ROOT/(k+".py")) for k in ("fuse294_eval","fuse294_metrics","fuse294_policy",
                "fuse294_fields","fuse294_net","stable294_eval","whole294_eval","watch_metric","reply294_policy",
                "reserve_backward","pulse_data","stable294_routes","stable294_far","stable294_data","stable294_policy")},
            methods=["whole","mean_gate","safe_net","fused","local","selective","repeat","commit",
                     "fused_only105","fused_only111"],targets=list(MAIN),
            rule="See design.json. Supplemental contrasts include open-loop commit, one-stage-only, mean vs conservative. No tuning on these layouts. Quality uses common eligible parents reached by fused.")
def build_predictions(d):
    frozen=Frozen()
    route=trajectories(d["tape"],frozen.routes)
    nets={k:Residual(k) for k in NAMES}
    n=len(route)
    previous=None
    actions=[];logs=[]
    for stage in (0,1):
        late=bool(stage)
        arg,ready=history(d,late)
        ri=np.repeat(np.arange(n),3 if late else 1)
        fields,echo,baseline,z=frozen.stage(arg,ready,late,route[ri],previous[ri] if late else None)
        if not late:previous=echo
        acts=decide(z,baseline,ready,late)
        curr={k:acts[k][0] for k in ("safe_net","mean_gate")}
        curr["whole"]=baseline
        stored=dict(ready=ready,old_turn=z["prob_turn"].mean(1),now=arg["x"][:,-1,:8],
             prior=z["prior"].mean(1),intent=z["intent"].mean(1),
             natural=z["natural"].mean(1),far=fields["extra"][:,-8:])
        for k,net in nets.items():
            u=net.predict(fields)
            out=plan(z,u,baseline,ready,late)
            curr[k]=out["now"]
            stored[k+"_gate"]=u["gate"].mean(1)
            stored[k+"_shift"]=u["turn"].mean(1)
            if k=="fused":
                stored.update(out)
                stored["gain"]=u["reward"].mean(1)
                stored["warning"]=u["warning"].mean(1)
        actions.append(curr)
        logs.append(stored)
    r=np.arange(n)
    def combine(first,second):return 3*first+second[3*r+first]
    a,b=actions
    plans={k:combine(a[k],b[k]) for k in a}
    plans["fused_only105"]=combine(a["fused"],b["whole"])
    plans["fused_only111"]=combine(a["whole"],b["fused"])
    plans["commit"]=3*a["fused"]+np.where(logs[1]["ready"][3*r+a["fused"]],logs[0]["next"],0)
    plans.update(selective=np.zeros(n,int),repeat=np.full(n,9,int))
    z={}
    for late,k in enumerate(("mid","late")):
        idx=r if late==0 else 3*r+a["fused"]
        y,valid=targets(d,bool(late))
        mask=np.repeat(d["role"]<8,3 if late else 1)&valid&logs[late]["ready"]
        for name,u in dict(**logs[late],eligible=mask,shift=y["shift"],gate=y["gate"]).items():
            z[k+"_"+name]=u[idx]
    return plans,z

def evaluate(tag):
    assert preset()==read(SEAL)
    _,loader=bind()
    d,proof=loader.checked(tag)
    assert not set(d["board"])&set(read(MODEL/"fit.json")["boards"])
    assert not set(d["board"])&set(read(FOLDER/"fit.json")["boards"])
    proof=verify_rollout(d,proof)
    proof["health"]={str(i):int((d["health"]==i).sum()) for i in np.unique(d["health"])}
    assert not (d["health"]&8).any()
    gold=read(OUT/(tag+"_gold.json"))["result"]
    r=np.arange(len(d["side"]));n=len(gold["winner"])
    d["gold_ok"]=np.r_[np.array(gold["valid"],bool),np.zeros(len(r)-n,bool)]
    d["gold_fouls"]=np.zeros((len(r),3),int)
    d["gold_fouls"][:n]=np.asarray(gold["foul_counts"],int)[r[:n],d["side"][:n]]
    plans,z=build_predictions(d)
    assert set(plans)==set(read(SEAL)["methods"])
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
    print(tag,raw["proof"]["replay"],raw["stats"]["fused"]["changes"])
def examples(d,z,plans):
    choose=np.random.default_rng(3500)
    keep=np.sort(np.concatenate([choose.permutation(np.flatnonzero((d["side"]==i)&(plans["fused"]==j)))[:12] for i in (0,1) for j in range(9)]))
    parent=plans["fused"][keep]//3
    s={k:d[k][keep] for k in ("first_act","first_stage","first_fresh","side","tape","board","role")}
    for key,ix in (("mid_",np.zeros_like(parent)),("",parent*3)):
        for k in ("x","tracks","stage","ready"):s[key+k]=d[key+k][keep,ix]
    s.update({k:z[k][keep] for k in ("mid_intent","mid_prior","mid_table","late_intent","late_prior","late_table","mid_next","mid_fused_gate","late_fused_gate","mid_fused_shift","late_fused_shift")})
    s["path"]=plans["fused"][keep]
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
       passed=[k for k in MAIN if stable and stats[k]["criteria"] and
                all(read(OUT/t/"results.json")["stats"][k]["effects"][k+"_whole_win"]["net"]>=0 for t in SETS)])
    save(OUT/"report.json",result)
    print("replay",stable,"passed",result["passed"])
    for k in MAIN:print(k,stats[k]["n"],stats[k]["changes"],stats[k]["simultaneous"])
if __name__=="__main__":
    task=sys.argv[1]
    if task=="lock":
        if SEAL.exists():raise FileExistsError(SEAL)
        print(check());save(SEAL,preset());print(digest(SEAL))
    elif task=="final":final()
    elif task in SETS:evaluate(task)
    else:raise ValueError(task)
