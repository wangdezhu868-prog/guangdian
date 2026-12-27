"""No training. Compare frozen controllers on matched full games. Replay and score only after sampling."""
import os,sys
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
from pathlib import Path
import numpy as np
from strategy_v2.whole294_records import unpack,ROOT,OUT,SETS,ROSTER,batch,digest,read,save
from strategy_v2.whole294_metrics import paths,domain,summary
from strategy_v2.confirm294_eval import choose
from strategy_v2.whole294_seal import SEAL,plan,F
from strategy_v2.whole294_plan import Forecast,pick
from strategy_v2.reserve_protocol import MODEL
from strategy_v2.reserve_live import Predictor
from strategy_v2.reserve_play import forecast,tree
from strategy_v2.pulse_data import join
from strategy_v2.watch_metric import auc,categorical

NETS=("response","independent","forest","blend")
def move_at(d,a,late):
    n=len(d["side"]);r=np.arange(n)
    idx=(a*3 if late else np.zeros(n,int))[:,None]+np.arange(3)
    mm=d["mm" if late else "mid_mm"][:,:,4,:4].astype(float).reshape(n,-1,2,2)
    xy=mm[r[:,None],idx,1-d["side"][:,None]]
    home=np.where(d["side"][:,None]==0,xy[:,:,0]>=2600,xy[:,:,0]<=400)&(np.abs(xy[:,:,1]-1000)<=300)
    return np.linalg.norm(xy[:,1:]-xy[:,:1],axis=-1),home

def forecasts(d,mid,last,ids):
    net=Forecast(F)
    old=Predictor(MODEL)
    n=len(ids);r=np.arange(n)
    a,b=divmod(ids,3)
    cache={}
    report={}
    preds={}
    for k,obj,late,idx,move in (("mid",mid,False,r,a),("late",last,True,3*r+a,b)):
        y=net.predict(obj,late)
        preds[k]={name:pick(y[name],obj["legal"]) for name in NETS}
        for name in NETS:cache[k+"_q_"+name]=y[name]
        q={key:val[idx] for key,val in y.items()}
        use=(d["role"]<8)&d["valid"].all(1)&obj["clean"][idx]
        local={key:obj[key][idx] for key in ("x","p","h")}
        prev=forecast(old,local)
        ot=tree(local,k,MODEL)
        z=obj["pair"][idx]
        label=z[:,:,1]%5
        pair=q["joint"][:,:,1].reshape(n,2,5,5)
        future=np.concatenate((q["original"][:,1:2],pair.sum(-2)),axis=1)
        oldp=prev[0][:,:,1].reshape(n,3,5,5).sum(-2)
        treep=q["tree"][:,6:21].reshape(n,3,5)
        context=local["x"][:,-1]
        vx,vy=context[:,4]*.9,context[:,5]*.9
        persist=np.where(vx*vx+vy*vy<.01,0,np.where(abs(vx)>abs(vy),np.where(vx>0,1,2),np.where(vy<0,3,4)))
        delta,home=move_at(d,a,late)
        assert np.array_equal(z[:,1:,1]//5,np.broadcast_to(label[:,:1],(n,2)))
        changed=label[:,1:]!=label[:,:1]
        fields=dict(direction=label,response=future,tree=treep,prior=oldp,prior_tree=ot[:,:15].reshape(n,3,5),
                    delta=delta,home=home,distance=q["distance"]*1000.,tree_distance=q["tree"][:,21:23]*1000.,
                    shift=q["shift"][:,:,1],oldshift=prev[1][:,1:,1],treeshift=q["tree"][:,2:4],
                    displaced=q["event"][:,:,[1,3]].sum(-1),treedisplaced=q["tree"][:,4:6],
                    move=move,eligible=use,persist=persist,joint=pair,ready=obj["legal"][idx])
        for key,v in fields.items():cache[k+"_"+key]=v
    rows=3*r
    chosen={name:3*v+preds["late"][name][rows+v] for name,v in preds["mid"].items()}
    return chosen,cache

def bmetric(z,stage):
    v={k[len(stage)+1:]:a for k,a in z.items() if k.startswith(stage+"_")}
    u=v["eligible"];target=v["direction"]
    changed=target[:,1:]!=target[:,:1]
    y=v["delta"]>=150.
    def metric(score,actual):
        a=actual[u];p=score[u]
        return dict(auc=auc(p,a),brier=float(((p-a)**2).mean()),expected=float(p.mean()),actual=float(a.mean()))
    res=dict(n=int(u.sum()),persistence=float((target[u]==v["persist"][u,None]).mean()),
        label="3s requested direction and centre distance from continuing under same 105 parent")
    for k in ("response","prior","tree","prior_tree"):
        res[k]=categorical(v[k][u],target[u])
    for k in ("shift","oldshift","treeshift"):res[k]=metric(v[k],changed)
    for k in ("displaced","treedisplaced"):res[k]=metric(v[k],y)
    for k in ("distance","tree_distance"):res[k+"_mae"]=float(abs(v[k][u]-v["delta"][u]).mean())
    res["zero_mae"]=float(v["delta"][u].mean())
    act=(v["move"][:,None]==np.array([1,2]))&u[:,None]
    dep=v["home"][:,:1]&~v["home"][:,1:]
    back=~v["home"][:,:1]&v["home"][:,1:]
    res["selected"]=dict(n=int(act.sum()),turn=int(changed[act].sum()),moved=int(y[act].sum()),depart=int(dep[act].sum()),
        returned=int(back[act].sum()),turn_no_displacement=int((changed&~y)[act].sum()),
        displacement_no_turn=int((~changed&y)[act].sum()),movement_probability_sum=float(v["displaced"][act].sum()),
        changed_probability_sum=float(v["shift"][act].sum()))
    return res

def light(d):
    n=len(d["board"])
    ids=np.r_[np.arange(9),0]
    steps=d["first_act"][:,None]*9+d["mid_act"][:,ids//3]*3+d["act"]
    a,b=d["score"],d["at_stop"]
    coast=(a!=b).any(2)
    sign=lambda t:np.sign(t[:,:,0]-t[:,:,1])
    addon=d["draw"]&d["gold_ok"][:,None]
    total=d["risk"].sum(2)+addon*d["gold_fouls"].sum(1)[:,None]
    return dict(sequence=steps,all_alert=(d["risk"]>0).any(2),match_warnings=total,match_alert=total>0,coast=coast,reversed=sign(a)!=sign(b),
        **{k:d[k] for k in ("win","valid","lead","alert","points","warnings","reg","draw","at_stop","score","regular","risk")})

def evaluate(tag):
    assert plan()==read(SEAL)
    result=dict(seal=digest(SEAL),source=digest(ROOT/"whole294_eval.py"),proof=[])
    dst=OUT/tag
    halves=[];moves=[];delayed=[]
    for arm in (0,1):
        d,proof=unpack(tag,arm)
        mid,last=batch(d),batch(d,True)
        ids,q,w=choose(mid,last)
        row=np.arange(len(ids))
        assert np.array_equal(d["mid_act"][row,ids//3],ids//3)
        assert np.array_equal(d["act"][row,ids],ids%3)
        moves.append(ids)
        delayed.append(pick(w[::3,1:],last["legal"][::3]))
        halves.append(light(d))
        result["proof"].append(proof)
        if arm==0:
            data={k:d[k] for k in ("role","side","board","gold","gold_fouls","gold_ok","delay","dr","first_option","first_base")}
            data["first"]=d["first_act"]
            other,cache=forecasts(d,mid,last,ids)
            cache.update(greedy_q=q,greedy_end=w)
            from strategy_v2.whole294_verify import subset
            fixture=subset(d,dict(whole=ids),cache,list(SETS).index(tag))
            np.savez_compressed(dst/"fixture.npz",**fixture)
            result["fixture"]=digest(dst/"fixture.npz")
            for k,a in other.items():
                assert np.array_equal(d["mid_act"][row,a//3],a//3) and np.array_equal(d["act"][row,a],a%3)
        else:
            assert np.array_equal(data["first_base"],d["first_base"])
            assert np.array_equal(data["gold"],d["gold"])
            data.update(alternative=d["first_act"])
            cache.update(other_q=q,other_end=w)
        print(tag,arm,proof["valid"],flush=True)
        del d,mid,last
    data.update({k:np.concatenate([p[k] for p in halves],axis=1) for k in halves[0]})
    policies=paths(data["first"],*moves,*delayed,other)
    assert (data["sequence"][row,policies["read"]]==0).all()
    assert (data["sequence"][row,policies["repeat"]]==0).all()
    seq=data["sequence"][row,policies["whole"]]
    assert (seq==data["first"]*9+moves[0]).all()
    assert np.array_equal(seq==0,policies["whole"]==policies["read"])
    result.update(domain(data,policies))
    result["forecasts"]={k:bmetric(cache,k) for k in ("mid","late")}
    for name,table in (("outcomes",data),("policies",policies),("output",cache)):
        f=dst/(name+".npz")
        np.savez_compressed(f,**table)
        result[name]=digest(f)
    save(dst/"results.json",result)
    print(result["external"]["effects"]["whole_read_win"])
def archive(tag,fields=("outcomes","policies","output")):
    folder=OUT/tag
    stamp=read(folder/"results.json")
    assert stamp["seal"]==digest(SEAL) and stamp["source"]==digest(ROOT/"whole294_eval.py")
    out=[]
    for v in fields:
        p=folder/(v+".npz")
        assert digest(p)==stamp[v]
        with np.load(p,allow_pickle=False) as z:out.append(dict(z))
    return out
def final():
    assert plan()==read(SEAL)
    d,z,cache=[join(t) for t in zip(*(archive(k) for k in SETS))]
    s=summary(d,z,ROSTER)
    stats=dict(seal=digest(SEAL),code=digest(ROOT/"whole294_metrics.py"),source=digest(ROOT/"whole294_eval.py"),
        domains={k:digest(OUT/k/"results.json") for k in SETS},paired=s,forecasts={k:bmetric(cache,k) for k in ("mid","late")})
    save(OUT/"report.json",stats)
    a=s["external"]
    print("whole vs read",a["n"],a["effects"]["whole_read_win"],a["effects"]["whole_read_alert"],s["pass"])
if __name__=="__main__":
    tag=sys.argv[1]
    if tag in SETS:evaluate(tag)
    elif tag=="final":final()
    else:raise ValueError(tag)
