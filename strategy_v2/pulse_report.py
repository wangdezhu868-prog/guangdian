"""Pure assessment of frozen actions on nested pre-action forks. No fitting on evaluation labels."""
import sys
import numpy as np
from strategy_v2.pulse_data import ROOT,OUT,MODEL,read,digest,save,join,directions,events
from strategy_v2.pulse_arena import plan,LOCK,ROSTER,SETS,order,RIVALS,setup
from strategy_v2.pulse_live import Pulse,choices,steer,scores,POLICIES
from strategy_v2 import pulse_credit as credit
from strategy_v2.watch_metric import estimate,categorical,auc
from strategy_v2.watch_alt import gate

def check(tag):
    assert read(LOCK)==plan()
    assert read(credit.LOCK)==credit.plan()
    seed,dr,n=SETS[tag]
    folder=OUT/tag
    meta=read(folder/"manifest.json")
    assert meta["plan"]==digest(LOCK) and meta["roles"]==ROSTER
    assert all(meta[k]==v for k,v in read(folder/"design.json").items())
    assert meta["sha"]==digest(folder/"data.npz")
    gl=OUT/(tag+"_gold.json")
    g=read(gl)
    assert (g["info"],g["seed"],g["n"],g["dr"],g["plan"],g["rivals"])==(setup(),seed+800000,n,dr,digest(LOCK),list(RIVALS))
    for key,val in [*g["sha"].items(),*meta["sha256"].items()]:assert digest(ROOT.parent/key)==val
    with np.load(folder/"data.npz",allow_pickle=False) as f:d=dict(f)
    count=2*n*len(ROSTER)
    i=np.arange(count)
    assert np.array_equal(d["allocation_a"],order(seed,count,2))
    for t in (0,1):assert np.array_equal(d["allocation_b"][t],order(seed+33+t,count,4))
    assert np.array_equal(d["board"],seed+i//2%n)
    assert np.array_equal(d["role"],i//(2*n)) and np.array_equal(d["side"],i%2)
    assert (d["index"]==np.arange(8).reshape(2,4)).all()
    assert (d["early_x"][:,0,:131]==d["early_x"][:,1,:131]).all()
    assert (d["early_cmd"][:,0,0]==d["early_cmd"][:,1,0]).all()
    assert (d["cmd"][:,:,:,0]==d["cmd"][:,:,:1,0]).all()
    for key in ("stage","fresh","base"):
        assert (d[key]==d[key][:,:,:1]).all()
        assert (d["early_"+key]==d["early_"+key][:,:1]).all()
    for pre in ("early_",""):
        ready=(d[pre+"stage"]==8)&d[pre+"fresh"]
        assert (d[pre+"act"]==np.where(ready&(d[pre+"arm"]<3),d[pre+"arm"],0)).all()
        assert ((d[pre+"option"]>0)==(d[pre+"act"]>0)).all()
    ok=d["points"]>=0
    assert (d["health"][ok]==0).all()
    lead=d["score"][...,0]-d["score"][...,1]
    o=1+np.sign(lead).astype(int)
    side=d["side"][:,None,None]
    assert (d["regular"][ok]==np.where(o==1,-1,np.where(o==2,side,1-side))[ok]).all()
    assert (d["points"][ok]==(o/2.)[ok]).all()
    win=o==2
    valid=ok.copy()
    k=2*n*len(RIVALS)
    b=g["result"]
    gw=np.asarray(b["winner"])
    ga=np.asarray(b["valid"],bool)
    assert len(ga)==len(gw)==k and np.isin(gw[ga],[-1,0,1]).all()
    assert (np.asarray(b["health"])[ga]==0).all()
    valid[:k]&=(o[:k]!=1)|ga[:,None,None]
    win[:k]|=(o[:k]==1)&(gw[:,None,None]==side[:k])
    delta=d["risk"].astype(float)-d["early_base"][:,0,None,None,4:7]
    assert (delta[ok]>=0).all()
    d.update(valid=valid,win=win,alert=(delta>0).any(-1),warnings=delta.sum(-1),
             x=d["early_x"][:,0,:131],lead=lead,reg=o==2,draw=o==1)
    proof=dict(manifest=digest(folder/"manifest.json"),gold=digest(gl),gold_valid=int(ga.sum()),
           undecided=int(((gw<0)&ga).sum()),regular_valid=int(ok.sum()),seconds=meta["seconds"])
    return d,proof

def forecast(net,x):
    out=[net.forecast(a) for a in np.array_split(x,20)]
    y=[np.concatenate(v) for v in zip(*(p[0] for p in out))]
    tree=None if out[0][1] is None else np.concatenate([p[1] for p in out])
    return y,tree
def route(d,tag):
    model=Pulse(MODEL)
    y,_=forecast(model,d["x"])
    first=choices(d["x"],d["early_stage"][:,0],d["early_fresh"][:,0],y)
    d["early_p"]=y[0]
    d["early_w"]=scores(y)[0]
    pair=[]
    for r in (0,1):
        x=d["early_x"][:,r]
        s=d["stage"][:,r,0]
        h=d["fresh"][:,r,0]
        out,tree=forecast(model,x)
        z=choices(x,s,h,out,tree)
        assert np.array_equal(z["old"],gate(x,s))
        pair.append(z)
        if r==0:
            d["tree"]=tree
            for k,v in zip(("p","joint","behavior","shift","response","contact","sd"),out):d[k]=v
            d["stay"],d["gain"]=scores(out)
    for key in POLICIES:
        a=first.get(key,np.zeros(len(d["board"]),int))
        b=np.where(a==1,pair[1][key],pair[0][key])
        d["pol_"+key]=4*a+b
    d["pol_repeat"]=np.full_like(d["pol_old"],3)
    d["late_pulse"]=np.stack([p["pulse"] for p in pair],1)
    keys=["board","valid","role","x","early_act","early_base","early_cmd","early_path","late_pulse","points","win","alert"]
    if tag=="main":
        path=OUT/"main/credit_inputs.npz"
        if not path.exists():np.savez_compressed(path,**{k:d[k] for k in keys})
        else:
            with np.load(path,allow_pickle=False) as f:
                for k in keys:assert np.array_equal(d[k],f[k])
    elif tag=="noise":
        info=read(MODEL/"credit.json")
        assert info["plan"]==digest(credit.LOCK) and info["inputs"]==digest(OUT/"main/credit_inputs.npz")
        v=credit.predict(d["x"],model.early)
        move=credit.select(v)&(d["early_act"][:,1]>0)
        d["pol_credit"]=4*move+np.where(move,pair[1]["pulse"],pair[0]["pulse"])
        d["early_v"]=v
    for k in [a for a in d if a.startswith("pol_")]:
        u=d[k]
        i=np.arange(len(u))
        assert (d["early_act"][i,u//4]==u//4).all()
        assert (d["act"][i,u//4,u%4]==np.where(u%4==3,0,u%4)).all()
def velocity(d):
    proof=dict(n=0,changed=0,mismatch=0,max_error=0.)
    for pre in ("early_",""):
        if pre:active=d["early_act"]>0
        else:active=(d["early_act"][:,:,None]>0)|(d["act"]>0)
        a=d[pre+"local"];code=d[pre+"turns"]
        assert not code[~active].any()
        assert np.array_equal(a[~active][:,:,7:9],a[~active][:,:,9:])
        v=a[active].reshape(-1,11)
        c=code[active].reshape(-1)
        for j in range(0,len(c),24000):
            part=v[j:j+24000]
            cmd,ix=steer(np,part[:,:2],part[:,2:7],part[:,7:9])
            proof["n"]+=len(ix)
            proof["changed"]+=int((ix!=0).sum())
            proof["mismatch"]+=int((ix!=c[j:j+len(ix)]).sum())
            proof["max_error"]=max(proof["max_error"],float(abs(part[:,9:]-cmd).max()))
    return proof

def value(d,k,key):
    a=d["pol_"+key]
    return d[k][np.arange(len(a)),a//4,a%4]
def compare(d,scope,extra=False):
    use=scope&d["valid"].all((1,2))
    total=int(scope.sum())
    info=dict(n=int(use.sum()),total=total)
    pol=list(POLICIES)+["repeat"]+(["credit"] if extra else [])
    if not use.any():return info
    info["policies"]={}
    keys=("win","points","reg","draw","lead","alert","warnings")
    for a in pol:
        q=d["pol_"+a][use]
        info["policies"][a]=dict(early=int((q>=4).sum()),probe=int((q%4==1).sum()),direct=int((q%4==2).sum()),
           **{k:float(value(d,k,a)[use].sum()) for k in keys})
    diffs=dict(n=use,total=scope)
    info["changes"]={}
    pairs=[("advance","old"),("advance","pulse"),("pulse","old"),("reaction","pulse"),
           ("rush","pulse"),("joint","old"),("tree","old"),("pulse","hold"),("advance","hold"),
           ("repeat","hold")]+([("credit","old"),("credit","pulse"),("credit","hold")] if extra else [])
    for a,b in pairs:
        name=a+"_"+b
        for k in ("win","points","alert"):
            diff=value(d,k,a).astype(float)-value(d,k,b)
            diffs[name+"_"+k]=diff*use
        wins=value(d,"win",a).astype(int)-value(d,"win",b)
        info["changes"][name]=dict(actions=int(((d["pol_"+a]!=d["pol_"+b])&use).sum()),
                     plus=int(((wins>0)&use).sum()),minus=int(((wins<0)&use).sum()))
    def bound(a,v):return np.where(value(d,"valid",a),value(d,"win",a),v).astype(float)
    for j in (0,1):
        a,b="advance","old"
        diffs["worst_"+str(j)]=(bound(a,j)-bound(b,1-j))*(d["pol_"+a]!=d["pol_"+b])*scope
    info["effect"]=estimate(d["board"],diffs)
    return info

def diagnostics(d,scope):
    eligible=scope&d["valid"].all((1,2))&(d["act"][:,0,1]==1)
    first=scope&d["valid"].all((1,2))&(d["early_act"][:,1]==1)
    q=np.flatnonzero(eligible)
    def truth(x):return np.sign(x[:,2]-x[:,3]).astype(int)+1
    def state(p,y):
        return dict(**categorical(p,y),behind_auc=auc(p[:,0],y==0),behind=int((y==0).sum()),largest=float(np.bincount(y).max()/len(y)))
    past=truth(d["early_base"][first,0])
    now=truth(d["base"][q,0,0])
    legal=d["win"][q,0,:3]
    z=dict(early=state(d["early_p"][first],past),late=state(d["p"][q],now))
    z["cohorts"]={}
    for k in ("old","pulse","joint","reaction","tree"):
        picks=d["pol_"+k][q]
        action=picks>0
        diff=legal[np.arange(len(q)),picks].astype(int)-legal[:,0].astype(int)
        z["cohorts"][k]=[dict(n=int((now==j).sum()),released=int((action&(now==j)).sum()),gain=int(diff[now==j].sum())) for j in range(3)]
    cmd=directions(d["cmd"][q,0,:3])
    shift=cmd[:,1:]!=cmd[:,:1]
    event=events(d["base"][q,0,0,:2],d["path"][q,0,:3,:3,:2])
    steps=[]
    for j in range(3):
        p=d["behavior"][q,0,j]
        s=d["shift"][q,:,j]
        hit=shift[:,:,j]
        e=event[:,:,j]
        only=d["response"][q,:,j,:,1]
        steps.append(dict(**categorical(p,cmd[:,0,j]),majority=float(np.bincount(cmd[:,0,j]).max()/len(q)),
            shifted=int(hit.sum()),pairs=int(hit.size),shift_auc=auc(s,hit),shift_brier=float(((s-hit)**2).mean()),
            shift_null=float(hit.mean()*(1-hit.mean())),return_auc=auc(only[:,:,0],e[:,:,0]==1),
            leave_auc=auc(only[:,:,1],e[:,:,1]==1),return_only=int((e[:,:,0]==1).sum()),leave_only=int((e[:,:,1]==1).sum()),
            event_brier=float(((only-(e==1))**2).mean())))
    z["behavior"]=steps
    reg=d["points"][q,0,:3]
    z["forecast"]=dict(loss_auc=auc(-d["stay"][q],reg[:,0]==0),
           gain_rmse=float(((d["gain"][q]-(reg[:,1:]-reg[:,:1]))**2).mean()**.5),
           gain_zero=float(((reg[:,1:]-reg[:,:1])**2).mean()**.5))
    if "early_v" in d:
        target=credit.labels(d)[first]
        v=d["early_v"][first]
        z["credit"]=dict(n=len(v),predicted=v.mean(0).tolist(),observed=target.mean(0).tolist(),
               auc=[auc(v[:,j],target[:,j]>0) for j in range(v.shape[1])])
    return z

def audit(tag):
    d,proof=check(tag)
    route(d,tag)
    proof["motion"]=velocity(d)
    print(tag,proof,flush=True)
    base=OUT/tag
    keys=["board","side","role","valid","early_act","act","early_base","base","win","reg","draw","alert","warnings","lead","points",
          "early_p","early_w","p","gain","tree","stay","behavior","shift","response","sd","cmd","path"]
    picks=[k for k in d if k.startswith("pol_")]
    np.savez_compressed(base/"selected.npz",**{k:d[k] for k in keys+picks})
    ext=d["role"]<8
    out=dict(proof=proof,external=compare(d,ext,tag=="noise"),internal=compare(d,~ext,tag=="noise"),
             diagnostics=diagnostics(d,ext))
    save(base/"summary.json",out)
    return {k:d[k] for k in keys+picks if k!="pol_credit"},out

def both():
    a,x=audit("main")
    b,y=audit("noise")
    d=join([a,b])
    ext=d["role"]<8
    assert not set(a["board"])&set(b["board"])
    out=dict(primary=compare(d,ext),selfplay=compare(d,~ext),diagnostics=diagnostics(d,ext),
         internal_diagnostics=diagnostics(d,~ext),main=x,noise=y,plan=digest(LOCK),review=digest(ROOT/"pulse_report.py"))
    out["per_role"]={r:compare(d,d["role"]==i) for i,r in enumerate(ROSTER)}
    p=out["primary"]
    out["promote"]=bool(p["effect"]["advance_old_win"]["ci"][0]>0 and p["effect"]["advance_old_alert"]["net"]<=0)
    save(OUT/"report.json",out)
    print(p["n"],p["effect"]["advance_old_win"],p["changes"]["advance_old"],"passed",out["promote"])
if __name__=="__main__":
    if len(sys.argv)==2:audit(sys.argv[1])
    else:both()
