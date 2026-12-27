"""Compare forecasts for t=108 with and without the first three seconds of feedback.
Explore the initially unchosen 102s path separately. No labels as model inputs.
"""
from pathlib import Path
import sys,json
import numpy as np
from strategy_v2.whole294_study import OUT,load,sha,population
from strategy_v2.pulse_data import join,directions,MODEL
from strategy_v2.watch_metric import estimate,categorical,auc

def extract(tag):
    from strategy_v2.pulse_live import Pulse
    y=OUT/tag
    info=load(y/"manifest.json")
    assert load(y/"results.json")["proof"][0]["sample"]==sha(y/"manifest.json")
    for k,v in info["files"].items():assert sha(y/k)==v
    d,_,z,_=population([tag])
    with np.load(y/"prefix.npz",allow_pickle=False) as f:order=f["allocation"]
    n=len(d["board"])
    r=np.arange(n)
    parts=[]
    for j in range(2):
        with np.load(y/f"pass{j}.npz",allow_pickle=False) as f:
            if j==0:
                x=f["tape"]
                ok=f["first_fresh"]
            else:assert np.array_equal(x,f["tape"]) and np.array_equal(ok,f["first_fresh"])
            cmd=np.concatenate([f["first_cmd"],f["mid_cmd"][:,0,:20]],axis=1)
            xy=np.concatenate([f["first_mm"][:,:,:4],f["mid_mm"][:,0,:5,:4]],axis=1)
            parts.append(dict(cmd=cmd,xy=xy.reshape(n,10,2,2)[r,:,1-d["side"]],first=f["first_act"]))
    def branch(k):return np.stack([a[k] for a in parts],axis=1)[r[:,None],np.argsort(order.T,axis=1)]
    act=branch("first")
    assert (act[:,0]==d["first"]).all() and (act[:,1]==d["alternative"]).all()
    cmd=branch("cmd")
    assert np.array_equal(cmd[:,0,0],cmd[:,1,0])
    labels=directions(cmd)
    assert np.array_equal(labels[:,0,2],z["mid_direction"][:,0])
    net=Pulse(MODEL)
    pred=[]
    for i in range(0,n,96):
        w,_=net.forecast(x[i:i+96])
        pred.append(dict(behavior=w[2],shift=w[3]))
    q=join(pred)
    xy=branch("xy")[:,:,[1,4,9]]
    return dict(**q,labels=labels,ok=ok,xy=xy)

def game_data(tags):
    p=OUT/"reaction.npz"
    if len(tags)==1:return extract(tags[0])
    if not p.exists():
        src=[sha(OUT/tag/"results.json") for tag in tags]
        np.savez_compressed(p,**join([extract(tag) for tag in tags]),sources=src,model=sha(MODEL/"pulse.onnx"))
    if (OUT/"reaction.json").exists():assert load(OUT/"reaction.json")["sample"]==sha(p)
    with np.load(p,allow_pickle=False) as f:
        assert list(f["sources"])==[sha(OUT/k/"results.json") for k in tags]
        model=MODEL/"pulse.onnx"
        if not model.exists():model=OUT.parents[2]/"models/pulse/pulse.onnx"
        assert str(f["model"])==sha(model)
        return dict(f)
def summarize(tags):
    d,p,z,names=population(tags)
    data=game_data(tags)
    r=np.arange(len(d["board"]))
    ext=d["role"]<8
    opened=d["first"]>0
    test=data["ok"]&z["mid_eligible"]&ext
    truth=data["labels"][:,0,2]
    assert np.array_equal(truth,z["mid_direction"][:,0])
    old=data["behavior"][r,d["first"],2]
    latest=z["mid_response"][:,0]
    tree=z["mid_tree"][:,0]
    assert np.allclose(old.sum(1),1.,atol=.00001)
    def accuracy(mask):
        q=mask&test
        stats={k:categorical(a[q],truth[q]) for k,a in dict(before=old,updated=latest,tree=tree,prior=z["mid_prior"][:,0]).items()}
        a=old.argmax(-1)==truth
        b=latest.argmax(-1)==truth
        cols=dict(count=q,n=q,difference=q*b*1.-q*a)
        stats["repaired"]=int((q&~a&b).sum())
        stats["spoiled"]=int((q&a&~b).sum())
        stats["changed"]=int((q&(old.argmax(-1)!=latest.argmax(-1))).sum())
        stats["delta"]=estimate(d["board"],cols)["difference"]
        return stats
    results={key:accuracy(mask) for key,mask in dict(all=ext,opened=opened,stayed=~opened).items()}
    # Compare either selected intervention vs read, or randomized departure vs read on rejected states.
    alternate=np.where(opened,0,10)
    control=np.where(opened,10,0)
    move=d["first"]+d["alternative"]
    assert np.isin(move,[0,1,2]).all() and not ((d["alternative"]>0)&opened).any()
    eligible=ext&(move>0)&d["valid"][r,alternate]&d["valid"][r,control]
    assert data["ok"][eligible].all() and (p["read"]==control).all()
    # Both paths continue at 105 and 111 in this comparison.
    def diff(key):
        return d[key][r,alternate].astype(int)-d[key][r,control].astype(int)
    shift=data["labels"][:,0]!=data["labels"][:,1]
    loc=data["xy"].astype(float)
    gap=np.linalg.norm(loc[:,0]-loc[:,1],axis=-1)
    home=np.where(d["side"][:,None,None]==0,loc[:,:,:,0]>=2600,loc[:,:,:,0]<=400)&(abs(loc[:,:,:,1]-1000)<=300)
    back=home[r,alternate//10]&~home[r,control//10]
    leave=home[r,control//10]&~home[r,alternate//10]
    prob=data["shift"][r,np.maximum(0,move-1)]
    def effects(m):
        mask=m&eligible
        rec=dict(n=int(mask.sum()),more=int(((diff("win")>0)&mask).sum()),less=int(((diff("win")<0)&mask).sum()),
                 effects=estimate(d["board"],dict(n=mask,total=mask,**{k:diff(k)*mask for k in ("win","reg","draw","alert","match_alert")})))
        rec["responses"]=[]
        for j in range(3):
            t=shift[mask,j]
            pred=prob[mask,j]
            rec["responses"].append(dict(turn=int(t.sum()),move=int((gap[mask,j]>=150).sum()),
                  auc=auc(pred,t) if 0<t.sum()<len(t) else None,
                  brier=float(((t-pred)**2).mean()) if len(t) else None,
                  back=int(back[mask,j].sum()),leave=int(leave[mask,j].sum())))
        return rec
    subs=dict(accepted=opened,forced=~opened,probe=opened&(move==1),direct=opened&(move==2),
              forced_probe=~opened&(move==1),forced_direct=~opened&(move==2))
    result=dict(revision=results,first={k:effects(mask) for k,mask in subs.items()})
    if len(tags)>1:result.update(sample=sha(OUT/"reaction.npz"),model=str(data["model"]))
    return result
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--preview"])
    preview=len(sys.argv)>1
    v=summarize(["standard"] if preview else ["standard","random"])
    if not preview:
        dst=OUT/"reaction.json"
        if dst.exists():assert load(dst)==v
        else:dst.write_text(json.dumps(v,indent=2,allow_nan=False),"utf8")
    print(json.dumps(dict(correction=v["revision"]["all"]["delta"],first={k:y["effects"]["win"]["net"] for k,y in v["first"].items()})))
