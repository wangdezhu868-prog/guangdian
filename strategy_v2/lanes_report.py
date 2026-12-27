"""Standalone integrity checks and paired estimates for lanes. Replays local decisions on CPU."""
from pathlib import Path
import sys
import numpy as np
from strategy_v2.lanes_arena import (plan,LOCK,ROSTER,SETS,OUT,MODEL,ROOT,RIVALS,ARMS,save,read,digest,order,setup,change_flank,steer)
from strategy_v2.lanes_live import Lanes
from strategy_v2.lanes_net import LABELS,offset
from strategy_v2.lanes_motion import pos,update
from strategy_v2.watch_report import reference,Endpoint,SECOND
from strategy_v2.watch_data import direct3,scores,join
from strategy_v2.watch_metric import estimate,auc,categorical

def replay(d):
    check={}
    net=Lanes(MODEL)
    x=d["x"]
    parts=np.array_split(x,max(1,len(x)//96))
    predictions=[np.concatenate(t) for t in zip(*(net.predict(part) for part in parts))]
    check["errors"]={k:float(np.abs(d['pred_alert' if k=='alert' else k]-y).max()) for k,y in zip(LABELS,predictions)}
    # Do not conflate metres for unweighted anchor coordinates and unitless probabilities.
    ix=np.unravel_index(np.argmax(abs(d["paths"]-predictions[2])),d["paths"].shape)
    check["max_component_weight"]=float(d["weight"][ix[:3]])
    def center(w,p):return (w[...,None,None]*p).sum(2)
    check["expected_max_mm"]=float(abs(center(d["weight"],d["paths"])-center(*predictions[1:3])).max()*1000.)
    print(check,flush=True)
    assert max(v for k,v in check["errors"].items() if k!="paths")<.001,check
    assert check["expected_max_mm"]<1.,check
    for t in (21,51,101,151):
        d['prefix'+str(t)]=np.concatenate([net.profile(a[:,:t]) for a in parts])
    first,_,swing=reference(d)
    assert np.array_equal(swing,d["swing"])
    d["prior_command"]=first[2]
    d["prior_change"]=first[3]
    end=Endpoint(SECOND)
    assert np.array_equal(d["in2"][:,:,418:421].argmax(2),d["action"])
    active=d["valid2"]
    assert (active<=(d["action"]>0)).all() and not active[:,:3].any()
    assert not d["second"][~active].any()
    for i,j in zip(*np.where(active)):
        act,_=end.infer(1,d["in2"][i,j][None],d["prior2"][i,j][None])
        assert act==d["second"][i,j]
    check["second"]=int(active.sum())
    # Independent inference of each sign, using ONNX probabilities.
    m=d["turn"][:,5]
    for j in (0,1):
        z=m[:,j]
        selected=(swing==1)&np.isin(z[:,7],[1,3])
        rows=np.arange(len(x))
        proposal,margin,_=change_flank(np,z[:,:2],z[:,2:7],d["side"],z[:,8],
                  predictions[1][rows,swing],predictions[2][rows,swing],bool(j))
        assert np.array_equal(np.where(selected,proposal,z[:,8]),z[:,9])
    assert not (np.delete(d["turn"],5,axis=1)[...,8]!=np.delete(d["turn"],5,axis=1)[...,9]).any()
    # Roundoff across SIMD and CUDA can affect nearly tied candidates. Log any divergence.
    mismatch=0;err=0.;n=0
    for j in range(len(ARMS)):
        for i in range(0,len(x),128):
            v=d["local"][i:i+128,j].reshape(-1,11)
            codes=d["choice"][i:i+128,j].reshape(-1)
            if j in (4,5):
                m,a=steer(np,v[:,:2],v[:,2:7],v[:,7:9])
                mismatch+=int((a!=codes).sum())
                n+=len(a)
            else:
                m=v[:,7:9]
                assert not codes.any()
            err=max(err,float(np.abs(m-v[:,9:]).max()))
    check.update(window_rows=n,index_mismatch=mismatch,max_velocity_error=err)
    return check

def check(tag,full=True):
    assert read(LOCK)==plan()
    seed,dr,n=SETS[tag]
    name=OUT/tag
    meta=read(name/"manifest.json")
    assert meta["plan"]==digest(LOCK) and meta["arms"]==ARMS and meta["roles"]==ROSTER
    assert all(meta[k]==v for k,v in read(name/"design.json").items())
    assert meta["sha"]==digest(name/"data.npz")
    gold=OUT/(tag+"_gold.json")
    g=read(gold)
    assert (g["info"],g["seed"],g["n"],g["dr"],g["plan"],g["rivals"])==(setup(),seed+800000,n,dr,digest(LOCK),list(RIVALS))
    for key,val in [*g["sha"].items(),*meta["sha256"].items()]:assert digest(ROOT.parent/key)==val
    with np.load(name/"data.npz",allow_pickle=False) as f:d=dict(f)
    m=2*n*len(ROSTER)
    rows=np.arange(m)
    assert d["x"].shape==(m,171,58) and np.isfinite(d["x"]).all()
    assert np.array_equal(d.pop("allocation"),order(seed,m,len(ARMS)))
    assert np.array_equal(d["board"],seed+rows//2%n)
    assert not set(d["board"])&set(sum(read(MODEL/"manifest.json")["boards"],[]))
    assert np.array_equal(d["role"],rows//(n*2)) and np.array_equal(d["side"],rows%2)
    assert (d["action"][:,:3]==[0,1,2]).all() and (d["action"][:,3:]==d["swing"][:,None]).all()
    assert (d["cmd"][:,:,0]==d["cmd"][:,:1,0]).all()
    assert np.array_equal(d['eligible'],(d['stage']==8)&d["fresh"]&((d["x"][:,-1,12]-d["x"][:,-1,13])<-.14))
    assert (d["turn"][:,:,0,:7]==d["turn"][:,:1,0,:7]).all()
    ok=d["points"]>=0
    assert (d["health"][ok]==0).all()
    o=scores(d["score"])
    side=d["side"][:,None]
    assert (d["regular"][ok]==np.where(o==1,-1,np.where(o==2,side,1-side))[ok]).all()
    assert (d["points"][ok]==(o/2.)[ok]).all()
    win=o==2
    valid=ok.copy()
    b=g["result"]
    k=2*n*len(RIVALS)
    gw=np.asarray(b["winner"])
    ga=np.asarray(b["valid"],bool)
    assert len(ga)==len(gw)==k and np.isin(gw[ga],[-1,0,1]).all()
    assert (np.asarray(b["health"])[ga]==0).all()
    valid[:k]&=(o[:k]!=1)|ga[:,None]
    win[:k]|=(o[:k]==1)&(gw[:,None]==side[:k])
    alerts=d["risk"].astype(float)-d["base"][:,None,4:7]
    assert (alerts[ok]>=0).all()
    d["pred_alert"]=d.pop("alert")
    d.update(estimate_dir=direct3(d["cmd"]),outcome=o,valid=valid,win=win,alert=(alerts>0).any(2),
            events=alerts,near=(d["edge"]<=.015).sum(2),contact=(d["edge"]<=.002).sum(2))
    proof=dict(file=digest(name/"manifest.json"),gold=digest(gold),valid_gold=int(ga.sum()),
               draw_gold=int(((gw<0)&ga).sum()),valid_regular=int(ok.sum()),seconds=meta["seconds"])
    if full:proof["cpu"]=replay(d)
    return d,proof

def compare(d,scope):
    use=scope&d["valid"].all(1)
    if not use.any():return dict(n=0,total=int(scope.sum()))
    metrics=dict(win=d["win"],reg=d["outcome"]==2,draw=d["outcome"]==1,alert=d["alert"],
            near=d["near"]>0,contact=d["contact"]>0,near_ticks=d["near"],touch_ticks=d["contact"],
            ram=d["events"][:,:,0],pin=d["events"][:,:,1],deadlock=d["events"][:,:,2])
    stats={}
    q=d["eligible"].astype(int)
    ix=np.arange(len(use))
    plans=dict(read=0,probe=q,direct=q*2,replan=3,window=4,guided=5,replay=6)
    cols=dict(n=use,eligible=scope)
    for k,choice in plans.items():
        stats[k]={m:int(z[ix,choice][use].sum()) for m,z in metrics.items()}
    for m,z in metrics.items():
        y=z.astype(float)
        amb=(y[:,3]+y[:,6])*.5
        for key,values in dict(guided=y[:,5]-amb,window=y[:,4]-amb,forecast=y[:,5]-y[:,4],
                               repl_vs_read=amb-y[:,0],repl_vs_probe=amb-y[ix,q],
                               deploy=y[:,5]-y[:,0],noise=y[:,6]-y[:,3]).items():
            if m in ("win","reg","draw","alert","near","contact"):cols[key+"_"+m]=values*use
    flipped=d["turn"][:,5,: ,8]!=d["turn"][:,5,:,9]
    switches=(d["choice"]>0).sum(-1)
    diff=d["win"][:,5].astype(int)-d["win"][:,3].astype(int)
    changed=(d["action"][:,5]>0)
    g=d["win"][:,5].astype(int)
    v=d["valid"]
    worst=np.where(v[:,5],g,0.)-.5*sum(np.where(v[:,j],d["win"][:,j],1.) for j in (3,6))
    return dict(n=int(use.sum()),total=int(scope.sum()),plans=stats,paired=estimate(d["board"],cols),
             first=int(changed[use].sum()),second=np.bincount(d["second"][use,5],minlength=3).tolist(),
             revised=flipped[use].sum(0).tolist(),any_flip=int(flipped[use].any(1).sum()),
             steered=(switches[use]>0).sum(0).tolist(),counts=switches[use].sum(0).tolist(),
             control=np.bincount(d["choice"][use,5].ravel(),minlength=7).tolist(),
             gained=int((diff[use]>0).sum()),lost=int((diff[use]<0).sum()),worst_invalid_net=float(worst[scope].sum()),
             repeated_disagreement=int((d["win"][use,3]!=d["win"][use,6]).sum()))

def movement(d,scope):
    ok=scope&d["valid"][:,:3].all(1)&d["fresh"]
    m=int(ok.sum())
    if m==0:return dict(n=0)
    y=d["trajectory"][ok,:3,:2,:2]
    w,p=d["weight"][ok],d["paths"][ok]
    pred=(p*w[...,None,None]).sum(2)
    x=d["x"][ok]
    cur=offset(x)[:,None,None]
    v=x[:,-1,4:6][:,None,None]*.90
    cv=np.clip(cur+v*np.array([1.2,3.])[None,None,:,None],[.147,-.853],[2.853,.853])
    def err(a):return np.linalg.norm(a-y,axis=-1)*1000.
    out=dict(n=m,mean_mm={},by_action_mm={})
    for name,a in (("net",pred),("static",cur),("constant_speed",cv),("one_mode",p[np.arange(m)[:,None],np.arange(3)[None],w.argmax(2)])):
        out["mean_mm"][name]=err(a).mean((0,1)).tolist()
        out["by_action_mm"][name]=err(a).mean(0).tolist()
    z=d["turn"][ok,:3,1]
    now=pos(np,z[:,:,2:7].reshape(-1,5),np.repeat(d["side"][ok],3))
    q=update(np,w.reshape(-1,12),p.reshape(-1,12,2,2),now).reshape(m,3,12)
    corrected=(q[:,:,:,None]*p[:,:,:,1]).sum(2)
    fresh=(z[:,:,2]>=0)&(z[:,:,6]>=0)&(z[:,:,6]<.45)
    out["revised_3s"]=dict(n=int(fresh.sum()))
    for key,a in (("before",pred[:,:,1]),("revised",corrected),("hold",now.reshape(m,3,2))):
        out["revised_3s"][key]=float(np.linalg.norm((a-y[:,:,1])[fresh],axis=-1).mean()*1000.)
    dirs=d["estimate_dir"][ok,:3]
    changed=dirs[:,1:]!=dirs[:,:1]
    for k in ("command","prior_command"):
        a=d[k][ok]
        out[k]=[dict(base=categorical(a[:,0,t],dirs[:,0,t]),alt=categorical(a[:,1:,t],dirs[:,1:,t])) for t in range(3)]
    for k in ("change","prior_change"):
        a=d[k][ok]
        out[k]=[dict(auc=auc(a[:,:,t],changed[:,:,t]),brier=float(((a[:,:,t]-changed[:,:,t])**2).mean()),
                    rate=float(changed[:,:,t].mean())) for t in range(3)]
    return out

def styles(d):
    out={}
    for key,t in [("prefix21",12),("prefix51",30),("prefix101",60),("prefix151",90),("style",102)]:
        a=d[key]
        role=d["role"]
        seen=role<10
        y=a.argmax(1)
        counts=np.zeros((12,10),int)
        np.add.at(counts,(role,y),1)
        out[str(t)]=dict(known=categorical(a[seen],role[seen]),confusion=counts.tolist(),
            seen_confidence=float(a[seen].max(1).mean()),unseen_confidence=float(a[~seen].max(1).mean()),
            novel_auc=auc(-a.max(1),~seen))
    return out

def report(d):
    ext=d["role"]<8
    on=d["eligible"]
    groups=dict(external=ext,original=ext&on,other=ext&~on,selfplay=~ext,novel=d["role"]>=10,
      internal=(d["role"]>=8)&(d["role"]<10),active=ext&(d["swing"]>0))
    for i,k in enumerate(("raid","draw","recall"),1):
        groups[k]=ext&on&(d["option"][:,1]==i)
    return {tag:compare(d,mask) for tag,mask in groups.items()}

def run(tags):
    data=[];out=dict(plan=digest(LOCK),script=digest(Path(__file__)))
    for k in tags:
        d,meta=check(k)
        print(k,meta["valid_regular"],meta["cpu"],flush=True)
        out[k]=dict(meta=meta,**report(d))
        for field in ("in2","prior2","local","cmd","sequence"):
            del d[field]
        data.append(d)
    d=join(*data)
    assert len(np.unique(d["board"]))==sum(SETS[tag][2] for tag in tags)
    out["all"]=report(d)
    out["by_opponent"]={r:compare(d,d["role"]==i) for i,r in enumerate(ROSTER)}
    out["style"]=styles(d)
    ext=d["role"]<8
    out["motion"]={k:movement(d,v) for k,v in (("external",ext),("original",ext&d["eligible"]),("novel",d["role"]>=10))}
    for k in ("external","original","selfplay","novel"):
        s=out["all"][k];print(k,s["n"],s["paired"]["guided_win"],s["paired"]["guided_alert"])
    name="audit" if len(tags)==2 else tags[0]+"_audit"
    save(OUT/(name+".json"),out)
if __name__=="__main__":run(sys.argv[1:] or ["fast","var"])
