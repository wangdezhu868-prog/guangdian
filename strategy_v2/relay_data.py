"""Read paired 3s prefixes and 15s continuations. Verify that labels do not enter the input tape."""
import numpy as np
from strategy_v2.relay_protocol import OUT,LOCK,SETS,ROSTER,PRIOR,digest,save,read,ROOT,base,ARMS
from strategy_v2.relay_arena import DESIGN,design,assignments
from strategy_v2.pulse_live import Pulse
from strategy_v2.pulse_data import events,directions
from strategy_v2.relay_rules import release,prior,align,ARM_INDEX

def checked(tag):
    seed,dr,n=SETS[tag]
    folder=OUT/tag
    m=read(folder/"manifest.json")
    assert read(DESIGN)==design() and m["plan"]==digest(DESIGN)
    assert all(m[k]==v for k,v in read(folder/"design.json").items())
    assert m["sha"]==digest(folder/"data.npz")
    p=OUT/(tag+"_gold.json")
    q=read(p)
    assert (q["info"],q["plan"],q["seed"],q["n"],q["dr"],q["rivals"])==(base.setup(),digest(LOCK),seed+800000,n,dr,list(base.RIVALS))
    for k,v in [*m["sha256"].items(),*q["sha"].items()]:assert digest(ROOT.parent/k)==v
    with np.load(folder/"data.npz",allow_pickle=False) as f:d=dict(f)
    count=n*2*len(ROSTER)
    r=np.arange(count)
    assert np.array_equal(d["role"],r//(n*2)) and np.array_equal(d["side"],r%2)
    assert np.array_equal(d["board"],seed+(r//2)%n)
    a,b=assignments(seed,count)
    assert np.array_equal(a,d["allocation"]) and np.array_equal(np.concatenate(b),d["sub"])
    assert (d["index"]==np.arange(8)).all()
    assert (d["first_offer"]==np.arange(3)).all()
    assert (d["arm"]==np.array(ARMS)[:,0]).all()
    assert (d["child"]==[0,0,0,1,1,2,1,2]).all()
    assert d["x"].shape==(count,171,58) and np.isfinite(d["x"]).all()
    assert d["start"].shape==(count,68)
    assert (d["first_frames"][:,:,0]==d["x"][:,None,-1]).all()
    assert (d["first_cmd"][:,:,0]==d["first_cmd"][:,:1,0]).all()
    for k in ("first_stage","first_fresh","first_base"):assert (d[k]==d[k][:,:1]).all()
    for idx,sub in [(0,[0,3]),(1,[1,4,5]),(2,[2,6,7])]:
        for k in ("current","at3","frame","track"):assert (d[k][:,sub]==d[k][:,idx:idx+1]).all(),k
        assert (d["cmd"][:,sub,0]==d["cmd"][:,idx:idx+1,0]).all()
        assert (d["first_path"][:,idx,-1]==d["at3"][:,idx]).all()
    avail=(d["first_stage"]==8)&d["first_fresh"]
    assert (d["first_act"]==np.where(avail,d["first_offer"],0)).all()
    assert ((d["first_act"]>0)==(d["first_option"]>0)).all()
    execution=(d["arm"]>0)&avail[:,0:1]&d["track"]
    assert (d["actual"]==np.where(execution,d["child"],0)).all()
    assert ((d["actual"]>0)==(d["requested"]>0)).all()
    ok=d["points"]>=0
    assert (d["health"][ok]==0).all()
    side=d["side"][:,None]
    lead=d["score"][:,:,0]-d["score"][:,:,1]
    assert (d["regular"][ok]==np.where(lead==0,-1,np.where(lead>0,side,1-side))[ok]).all()
    assert (d["points"][ok]==(.5+.5*np.sign(lead))[ok]).all()
    g=q["result"]
    go=np.array(g["winner"])[:,None]
    ga=np.array(g["valid"],bool)
    k=n*2*len(base.RIVALS)
    assert len(go)==len(ga)==k and np.isin(go[ga],[-1,0,1]).all() and (np.array(g["health"])[ga]==0).all()
    valid=ok.copy()
    valid[:k]&=(lead[:k]!=0)|ga[:,None]
    wins=lead>0
    wins[:k]|=(lead[:k]==0)&(side[:k]==go)
    late=d["risk"].astype(float)-d["first_base"][:,:1,4:7]
    post=d["risk"].astype(float)-d["at3"][:,:,4:7]
    assert (late[ok]>=0).all() and (post[ok]>=0).all()
    d.update(win=wins,valid=valid,reg=lead>0,draw=lead==0,lead=lead,alert=(late>0).any(2),
       post=(post>0).any(2),warnings=late.sum(2),ok=ok)
    proof=dict(plan=digest(LOCK),gold=digest(p),data=m["sha"],valid=int(ok.sum()),gold_valid=int(ga.sum()),
           elapsed=m["seconds"],unknown_gold=int(((go[:,0]<0)&ga).sum()))
    return d,proof

def from_prefix(d):
    net=Pulse(PRIOR)
    batch=[net.forecast(x) for x in np.array_split(d["x"],24)]
    y=[np.concatenate(g) for g in zip(*(a for a,z in batch))]
    tree=np.concatenate([z for a,z in batch])
    assert np.allclose(d["delta"],tree[:,:2],rtol=0,atol=1.e-12)
    selected=release(d["x"],d["first_stage"][:,0],d["first_fresh"][:,0],tree[:,:2])
    assert np.array_equal(selected,d["control"]) and np.array_equal(d["opens"],selected==2)
    assert np.array_equal(d["gate"],selected==1)
    return y,tree

def actor_data(d):
    # Only the proposal, current branch-local observations and previously frozen ONNX outputs.
    y,tree=from_prefix(d)
    i=np.repeat(np.arange(len(d["role"])),2)
    a=np.tile([1,2],len(d["role"]))
    obs=np.concatenate((d["first_frames"][i,a],d["frame"][i,a,None]),1)
    ctx=prior([v[i] for v in y],tree[i],a)
    return align(obs,ctx),i,a

def make(d):
    x,i,a=actor_data(d)
    v=ARM_INDEX[a]
    sub=lambda k:d[k][i[:,None],v]
    # The 3s target needs the last six commands of a 20-tick prefix only.
    vx,vy=np.moveaxis(d["first_cmd"][:,:,14:20].mean(2),-1,0)
    act=np.where(vx*vx+vy*vy<.01,0,np.where(abs(vx)>abs(vy),np.where(vx>0,1,2),np.where(vy<0,3,4)))
    pair=act[i,0]*5+act[i,a]
    direction=directions(sub("cmd"))
    pose=sub("path")[:,:,:3,:2]
    event=events(d["at3"][i,a,:2],pose)
    zone=np.where(pose[...,0]<.8,0,np.where(pose[...,0]>2.2,2,1))
    reg=(sub("points")*2).astype(np.int64)
    role=d["role"][i]
    stage=d["first_act"][i,a]>0
    legal=stage&d["track"][i,a]
    any_valid=sub("ok").all(1)&d["ok"][i,0]
    clean=legal&any_valid
    return dict(x=x,i=i,arm=a,role=role,board=d["board"][i],clean=clean,legal=legal,pair=pair,direction=direction,
         event=event,zone=zone,reg=reg,post=sub("post").astype("f"),next_index=v,first=stage)

def cache(tag):
    folder=OUT/tag
    d,proof=checked(tag)
    z=make(d)
    proof.update(clean=int(z["clean"].sum()),active=int(d["opens"].sum()))
    path=folder/"sample.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            for k in z:assert np.array_equal(z[k],f[k])
    else:np.savez_compressed(path,**z)
    proof.update(sample=digest(path),source=digest(ROOT/"relay_data.py"))
    save(folder/"proof.json",proof)
    print(proof)
if __name__=="__main__":
    import sys
    cache(sys.argv[1])
