"""Archive audit and label generation. No referee information in features()."""
import numpy as np
from strategy_v2.reserve_protocol import ROOT,OUT,MODEL,LOCK,SETS,protocol,read,save,digest,base,ROSTER
from strategy_v2.reserve_arena import order
from strategy_v2.reserve_inputs import features
from strategy_v2.relay_rules import release
from strategy_v2.pulse_forest import predict,load
from strategy_v2.pulse_data import directions

parents=np.r_[np.arange(9)//3,0]
thirds=np.r_[np.arange(9)%3,0]
def in_goal(points,color):
    x=points[...,0];y=points[...,1]
    return (y>.7335)&(y<1.2665)&np.where(color==1,(x>.0335)&(x<.3665),(x>2.6335)&(x<2.9665))
def scores(position,c,v,side):
    use=in_goal(position,c[:,None])
    return np.stack([(use*v[:,None]*(c[:,None]==1+s[:,None,None])).sum(2) for s in (side,1-side)],-1)

def checked(tag):
    seed,dr,n=SETS[tag]
    f=OUT/tag
    m=read(f/"manifest.json")
    assert protocol()==read(LOCK) and m["plan"]==digest(LOCK)
    assert all(m[k]==v for k,v in read(f/"design.json").items())
    assert m["sha"]==digest(f/"data.npz")
    for k,v in m["sha256"].items():assert digest(ROOT.parent/k)==v,k
    with np.load(f/"data.npz",allow_pickle=False) as z:d=dict(z)
    count=2*n*len(ROSTER)
    r=np.arange(count)
    assert np.array_equal(d["board"],seed+(r//2)%n)
    assert np.array_equal(d["role"],r//(n*2)) and np.array_equal(d["side"],r%2)
    a,b=order(seed,count)
    assert np.array_equal(a,d["allocation"]) and np.array_equal(np.concatenate(b),d["sub"])
    assert (d["index"]==np.arange(10)).all() and (d["mid_index"]==np.arange(3)).all()
    for k in ("x","tracks","position","stage","ready","info"):
        assert (d["mid_"+k]==d["mid_"+k][:,:1]).all(),k
        assert (d[k]==d[k][:,parents*3]).all(),k
    assert (d["mid_x"][:,0,0]==d["tape"][:,-1]).all()
    assert (d["mid_cmd"][:,:,0]==d["mid_cmd"][:,:1,0]).all()
    assert (d["cmd"][:,:,0]==d["cmd"][:,parents*3,0]).all()
    assert np.array_equal(predict(d["tape"],load())[:,:2],d["delta"])
    assert np.array_equal(release(d["tape"],d["first_stage"],d["first_fresh"],d["delta"]),d["first_act"])
    for k,a in [("mid_",np.arange(3)),("",thirds)]:
        assert (d[k+"act"]==np.where(d[k+"ready"],a,0)).all()
        assert (d[k+"option"]==np.array([-1,1,4])[d[k+"act"]]).all()
        assert (d[k+"ready"]==(d[k+"x"][:,:,-1,6]>.5)).all()
    valid=d["points"]>=0
    c=d["color"];v=d["value"];s=d["side"]
    assert np.isin(c,[1,2]).all() and (v>0).all()
    assert (d["health"][valid]==0).all() and (d["settled"][valid]>0).all()
    assert np.isfinite(d["final"][valid]).all() and np.isfinite(d["velocity"][valid]).all()
    settled=scores(d["final"],c,v,s)
    assert (settled[valid]==d["score"][valid]).all()
    stop=scores(d["stop"],c,v,s)
    assert (np.abs(d["stop"]*1000.-d["mm"][:,:,-1,4:].reshape(count,10,32,2))[valid]<=.501).all()
    for k in ("mid_",""):
        assert (scores(d[k+"position"],c,v,s)==d[k+"info"][:,:,2:4]).all(),k
    lead=settled[...,0]-settled[...,1]
    assert (d["points"][valid]==(.5+.5*np.sign(lead[valid]))).all()
    assert (d["regular"][valid]==np.where(lead==0,-1,np.where(lead>0,s[:,None],1-s[:,None]))[valid]).all()
    win=lead>0
    proof=dict(sample=digest(f/"data.npz"),valid=int(valid.sum()),cases=count,seconds=m["seconds"])
    d["ok"]=valid.copy()
    if tag!="fit":
        q=OUT/(tag+"_gold.json")
        p=read(q)
        assert (p["info"],p["plan"],p["seed"],p["n"],p["dr"],p["rivals"])==(base.setup(),digest(LOCK),seed+800000,n,dr,list(base.RIVALS))
        for k,v in p["sha"].items():assert digest(ROOT.parent/k)==v,k
        size=2*n*len(base.RIVALS)
        z=p["result"]
        gold=np.array(z["winner"]);ok=np.array(z["valid"],bool)
        assert len(gold)==len(ok)==size and np.isin(gold[ok],[-1,0,1]).all() and (np.array(z["health"])[ok]==0).all()
        valid[:size]&=(lead[:size]!=0)|ok[:,None]
        win[:size]|=(lead[:size]==0)&(s[:size,None]==gold[:,None])
        proof.update(gold=digest(q),eligible=int(ok.sum()),unresolved=int(((gold<0)&ok).sum()))
        d["gold"]=np.r_[gold,np.full(count-size,-1)]
    late=d["risk"].astype(float)-d["first_base"][:,None,4:7]
    assert (late[d["ok"]]>=0).all()
    d.update(win=win,lead=lead,reg=lead>0,draw=lead==0,warnings=late.sum(2),valid=valid,
             alert=(late>0).any(2),at_stop=stop,actual=d["act"])
    return d,proof

def batch(d,late=False):
    n=len(d["board"])
    r=np.repeat(np.arange(n),3) if late else np.arange(n)
    a=np.tile(np.arange(3),n) if late else np.zeros(n,int)
    k="" if late else "mid_"
    def state(key):return d[k+key][r,a*3]
    prev=d["mid_act"][r,a] if late else np.zeros(n,int)
    x,p,h=features(state("x"),state("tracks"),d["side"][r],state("stage"),d["first_act"][r],prev,late)
    ids=a[:,None]*3+np.arange(3) if late else np.broadcast_to(np.arange(9),(n,9))
    def leaf(k):return d[k][r[:,None],ids]
    cmd=leaf("cmd") if late else d["mid_cmd"]
    u=directions(cmd)
    pair=u[:,:1]*5+u
    cur=state("position")
    c=d["color"][r]
    v=d["value"][r]
    other=c!=(1+d["side"][r,None])
    initial=in_goal(cur,c)[:,None]
    final=in_goal(leaf("final"),c[:,None])
    score=np.stack([((f&owner[:,None])*v[:,None]).sum(2) for owner in (~other,other) for f in (initial&~final,~initial&final)],-1)
    assert (score[leaf("ok")]>=0).all()
    delta=score[:,:,[1,3]]-score[:,:,[0,2]]
    assert (delta[leaf("ok")]==(leaf("score")-state("info")[:,None,2:4])[leaf("ok")]).all()
    returns=np.rint(2*(leaf("points")-leaf("points")[:,:1])).astype(int)+2
    risk=(leaf("risk")>state("info")[:,None,4:7]).any(2)
    health=leaf("ok").all(1)
    legal=state("ready")
    # Stale second readings collapse forced parent actions to continue. Do not duplicate them in fitting.
    unique=(a==0)|(prev>0)
    clean=health&legal&unique
    return dict(x=x,p=p,h=h,ids=ids,legal=legal,clean=clean,board=d["board"][r],role=d["role"][r],
            pair=pair,returns=returns,risk=risk.astype("f"),score=score.astype("f"),row=r,action=a)
def save_fit():
    d,q=checked("fit")
    outputs=[]
    for late in (False,True):
        t=batch(d,late)
        dst=OUT/"fit"/("late.npz" if late else "mid.npz")
        np.savez_compressed(dst,**t)
        outputs.append(dict(sha=digest(dst),clean=int(t["clean"].sum()),late=late))
    save(OUT/"data.json",dict(proof=q,files=outputs,source=digest(ROOT/"reserve_data.py")))
    print(q,outputs)
if __name__=="__main__":save_fit()
