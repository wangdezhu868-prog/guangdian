"""Whole-game held-out analysis. No learning during evaluation."""
import os,sys
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2.reply294_trial import ROOT,OUT,PREV,MODEL,LOCK,SETS,bind,protocol,digest,read,save
from strategy_v2.reply294_data import histories,sample
from strategy_v2.reply294_policy import IN,METHODS,Planner,recommendations
from strategy_v2.reply294_metrics import assess,quality
from strategy_v2.confirm294_eval import choose
from strategy_v2.reserve_report import motion
from strategy_v2.reserve_protocol import MODEL as OLD
from strategy_v2.whole294_eval import light
from strategy_v2.whole294_plan import Forecast
from strategy_v2.pulse_data import join

SEAL=OUT/"comparison.json"
def preset():
    from strategy_v2.reply294_net import design
    assert read(LOCK)==protocol()
    assert design()==read(MODEL/"design.json")
    for kind in ("full","blind"):
        m=read(MODEL/(kind+".json"))
        assert m["plan"]==digest(MODEL/"design.json") and m["onnx"]==digest(MODEL/(kind+".onnx"))
    tree=read(MODEL/"trees.json")
    assert tree["source"]==digest(ROOT/"reply294_tree.py")
    assert tree["data"]==digest(MODEL/"data.json")
    for k in ("mid","late"):assert digest(MODEL/(k+".npz"))==tree[k]["sha"]
    return dict(paths=list(METHODS),protocol=digest(LOCK),model=digest(MODEL/"design.json"),
       metadata=[digest(MODEL/(s+".json")) for s in ("full","blind","trees")],
       files={k:digest(ROOT/k) for k in ("reply294_eval.py","reply294_metrics.py","whole294_metrics.py","whole294_eval.py","whole294_plan.py")},
       scores="reply minus whole; other comparisons descriptive. Commit follows the frozen tentative action at 111 only if fresh; all alternatives obey the same stale measurement gate. Family regulation only.",
       predictions="Eligibility on fresh, unique, valid reached histories. At 111, take the parent reached by reply. Truth for the forecast prior was hidden until after the previous choice.")
def paths(scores,fresh):
    out=dict(selective=np.zeros(len(fresh[0]),int),repeat=np.full(len(fresh[0]),9,int))
    mid={k:recommendations(m,fresh[0],False) for k,m in scores[0].items()}
    late={k:recommendations(m,fresh[1],True) for k,m in scores[1].items()}
    r=3*np.arange(len(fresh[0]))
    for key in METHODS:
        name="reply" if key in ("late_reply","mid_reply","commit") else key
        before,provisional,_=mid[name]
        if key=="late_reply":before=np.zeros_like(before)
        ix=r+before
        update=late[name][0][ix]
        if key=="commit":update=np.where(fresh[1][ix],provisional,0)
        if key=="mid_reply":update=np.zeros_like(update)
        out[key]=before*3+update
    return out,mid["reply"][1]
def evidence(s,z,q,idx,k,choice,predictor):
    pk=("previous","prior","original","joint","turn","movement","effect","displaced","tree")
    ref={name:z[name][idx] for name in pk}
    for name in ("prev","xy","vel","pair","loc","signs"):ref[name]=s[name][idx]
    def pos(a):return a[:,-1,2:4]*np.array([3.,1.])
    prior=predictor.predict({name:s[name][idx] for name in ("x","p","h")},k=="late")
    alt=prior["joint"][:,:,1].reshape(len(idx),2,5,5).sum(-2)
    ref.update(old_direction=np.concatenate([prior["original"][:,1:2],alt],1),old_turn=prior["shift"][:,:,1],
        old_far=prior["event"][:,:,[1,3]].sum(-1),now_at=pos(s["x"][idx]),prior_at=pos(s["past"][idx]),
        chosen=choice,moved=s["displaced"][idx].astype(bool),eligible=(s["role"][idx]<8)&s["clean"][idx],
        q=q["reply"][idx],old_q=q["whole"][idx],forecast=s["x"][idx,-1,6]>.5)
    return {k+"_"+key:u for key,u in ref.items()}

def fixture(d,plans,cache):
    rng=np.random.default_rng(1782)
    keep=np.sort(np.concatenate([rng.permutation(np.flatnonzero((d["side"]==i)&(plans["reply"]==j)))[:14]
                     for i in (0,1) for j in range(9)]))
    a=plans["reply"][keep]//3
    z={k:d[k][keep] for k in ("tape","side","first_stage","first_act","first_fresh","board","role")}
    for prefix,idx in (("mid_",np.zeros_like(a)),("",3*a)):
        for k in ("x","tracks","stage","ready"):z[prefix+k]=d[prefix+k][keep,idx]
    for k in ("mid","late"):
        for m in ("turn","joint","prior","q","effect","movement"):z[k+"_"+m]=cache[k+"_"+m][keep]
    z.update(plan=plans["reply"][keep],original=plans["whole"][keep],opening=cache["opening"][keep])
    return z
def load_game(tag):
    _,reader=bind()
    d,proof=reader.checked(tag)
    assert not set(d["board"])&set(read(MODEL/"data.json")["boards"])
    proof["movement"]=motion(d)
    assert proof["movement"]["mismatch"]==0 and proof["movement"]["max_error"]==0.
    gold=read(OUT/(tag+"_gold.json"))["result"]
    n=len(gold["winner"])
    d["gold_ok"]=np.r_[np.array(gold["valid"],bool),np.zeros(len(d["side"])-n,bool)]
    d["gold_fouls"]=np.zeros((len(d["side"]),3),int)
    d["gold_fouls"][:n]=np.asarray(gold["foul_counts"],int)[np.arange(n),d["side"][:n]]
    return d,proof,reader
def evaluate(tag):
    assert preset()==read(SEAL)
    d,proof,reader=load_game(tag)
    n=len(d["board"]);r=np.arange(n)
    mid=reader.batch(d);last=reader.batch(d,True)
    rows=[sample(d,b,x,late) for late,(b,x) in enumerate(zip((mid,last),histories(d,mid,last)))]
    planner=Planner(MODEL,OLD)
    y,q=zip(*(planner.batch({k:s[k] for k in IN},late) for late,s in enumerate(rows)))
    choices,opening=paths(q,(mid["legal"],last["legal"]))
    original,_,_=choose(mid,last)
    assert np.array_equal(original,choices["whole"])
    for key,action in choices.items():
        if key=="repeat":continue
        assert np.array_equal(action//3,d["mid_act"][r,action//3]),key
        assert np.array_equal(action%3,d["act"][r,action]),key
    a,b=divmod(choices["reply"],3)
    oldnet=Forecast(PREV/"model")
    cache=evidence(rows[0],y[0],q[0],r,"mid",a,oldnet)
    cache.update(evidence(rows[1],y[1],q[1],3*r+a,"late",b,oldnet),opening=opening)
    data=light(d)
    data.update(**{k:d[k] for k in ("board","side","role","gold","gold_ok","first_option","gold_fouls")},
                first=d["first_act"],fresh=last["legal"][3*r+a])
    result=dict(seal=digest(SEAL),proof=proof,stats=assess(data,choices),
                predictions={k:quality(cache,k) for k in ("mid","late")})
    for key,tab in (("fixture",fixture(d,choices,cache)),("output",cache),("outcomes",data),("choices",choices)):
        p=OUT/tag/(key+".npz")
        np.savez_compressed(p,**tab)
        result[key]=digest(p)
    save(OUT/tag/"results.json",result)
    print(tag,result["stats"]["primary"]["effects"]["reply_whole_win"])
def final():
    assert preset()==read(SEAL)
    keys=("outcomes","choices","output","fixture")
    files={k:[] for k in keys}
    for tag in SETS:
        proof=read(OUT/tag/"results.json")
        assert proof["seal"]==digest(SEAL)
        for k in keys:
            p=OUT/tag/(k+".npz")
            assert digest(p)==proof[k]
            with np.load(p,allow_pickle=False) as f:files[k].append(dict(f))
    data,choices,cache,examples=[join(files[k]) for k in keys]
    p=OUT/"example.npz"
    np.savez_compressed(p,**examples)
    result=dict(seal=digest(SEAL),sources={k:digest(OUT/k/"results.json") for k in SETS},sample=digest(p),
            stats=assess(data,choices,True),predictions={k:quality(cache,k) for k in ("mid","late")})
    save(OUT/"report.json",result)
    print(result["stats"]["passed"],result["stats"]["primary"]["effects"]["reply_whole_win"])
if __name__=="__main__":
    key=sys.argv[1]
    if key=="freeze":
        if SEAL.exists():raise FileExistsError(SEAL)
        save(SEAL,preset())
        print(digest(SEAL))
    elif key=="final":final()
    elif key in SETS:evaluate(key)
    else:raise ValueError(key)
