"""Hash and replay all siblings separately. Align by the branch chosen per row."""
import numpy as np
from strategy_v2.whole294_gpu import ROOT,OUT,LOCK,SETS,ROSTER,base,allocate,protocol,digest,read,save
from strategy_v2.reserve_data import parents,thirds,release,predict,load,scores,batch
from strategy_v2.reserve_report import motion
def pull(f,k):
    with np.load(f,allow_pickle=False) as z:return z[k]
def unpack(tag,arm):
    assert tag in SETS and arm in (0,1)
    seed,dr,n=SETS[tag]
    f=OUT/tag
    m=read(f/"manifest.json")
    assert protocol()==read(LOCK) and m["plan"]==digest(LOCK)
    assert all(m[k]==v for k,v in read(f/"design.json").items())
    assert len(m["signatures"])==2 and all(len(s)==5 for s in m["signatures"])
    assert m["signatures"][0][0]==m["signatures"][1][0]
    for k,h in m["files"].items():assert digest(f/k)==h
    for k,h in m["sha256"].items():assert digest(ROOT.parent/k)==h,k
    with np.load(f/"prefix.npz",allow_pickle=False) as z:d=dict(z)
    count=2*n*len(ROSTER)
    r=np.arange(count)
    assert np.array_equal(d["board"],seed+(r//2)%n)
    assert np.array_equal(d["role"],r//(2*n)) and np.array_equal(d["side"],r%2)
    assert np.array_equal(d["prefix"][:,-1],d["start"])
    for k in ("prefix","color","value","dr","delay"):
        arr=d[k][:,0] if k=="prefix" else d[k]
        assert np.array_equal(arr,arr[(r//2)%n*2]),k
    arms,extra=allocate(seed,count)
    assert np.array_equal(arms,d["allocation"]) and np.array_equal(d["extra"],extra)
    rows=(arms[0]!=arm)
    with np.load(f/"pass0.npz",allow_pickle=False) as x,np.load(f/"pass1.npz",allow_pickle=False) as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            first=x[k];second=y[k]
            assert first.shape==second.shape and first.dtype==second.dtype
            if k in ("tape","delta","first_base","first_stage","first_fresh"):assert np.array_equal(first,second),k
            if k=="first_cmd":assert np.array_equal(first[:,0],second[:,0])
            first[rows]=second[rows]
            d[k]=first
    assert (d["index"]==np.arange(10)).all() and (d["mid_index"]==np.arange(3)).all()
    for k in ("x","tracks","position","stage","ready","info"):
        assert (d["mid_"+k]==d["mid_"+k][:,:1]).all(),k
        assert (d[k]==d[k][:,parents*3]).all(),k
    assert (d["mid_x"][:,0,0]==d["tape"][:,-1]).all()
    assert (d["mid_cmd"][:,:,0]==d["mid_cmd"][:,:1,0]).all()
    assert (d["cmd"][:,:,0]==d["cmd"][:,parents*3,0]).all()
    assert np.array_equal(predict(d["tape"],load())[:,:2],d["delta"])
    primary=release(d["tape"],d["first_stage"],d["first_fresh"],d["delta"])
    alt=np.where((primary==0)&(d["first_stage"]==8)&d["first_fresh"],d["extra"],0)
    assert np.array_equal(alt if arm else primary,d["first_act"])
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
    proof=dict(sample=digest(f/"manifest.json"),valid=int(valid.sum()),cases=count,seconds=m["seconds"])
    d["ok"]=valid.copy()
    if tag in SETS:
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
        counts=np.asarray(z["foul_counts"],int)
        assert counts.shape==(size,2,3) and (counts>=0).all()
        d["gold_fouls"]=np.zeros((count,3),int)
        d["gold_fouls"][:size]=counts[np.arange(size),s[:size]]
        d["gold_ok"]=np.r_[ok,np.zeros(count-size,bool)]
    late=d["risk"].astype(float)-d["first_base"][:,None,4:7]
    assert (late[d["ok"]]>=0).all()
    d.update(win=win,lead=lead,reg=lead>0,draw=lead==0,warnings=late.sum(2),valid=valid,
             alert=(late>0).any(2),at_stop=stop,actual=d["act"])
    proof["motion"]=motion(d)
    assert proof["motion"]["mismatch"]==0 and proof["motion"]["max_error"]==0.
    return d,proof
