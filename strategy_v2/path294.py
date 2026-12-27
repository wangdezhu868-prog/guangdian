"""Compact browseable replay of every jointly eligible external start, no future info used in inference."""
import sys,base64,json
from pathlib import Path
import numpy as np
from strategy_v2.pulse_data import ROOT,directions,read,digest,save
from strategy_v2.shift294_trial import ROLES
from strategy_v2.anticipate294 import forecast
from strategy_v2.duel294_live import outputs

SLOTS=(0,160,360)
def encode(v):
    return base64.b64encode(np.asarray(v,dtype="<i2").tobytes()).decode()
def load(path,name):
    assert digest(path/(name+".npz"))==read(path/(name+".json"))["data_sha"]
    with np.load(path/(name+".npz")) as z:return dict(z)
def heading(u):
    return directions(u[:,:,:,9:11])
def dataset(path,tag,duel):
    d=load(path/tag,"play")
    g=load(path/tag,"gold")
    n=len(g["valid"])
    assert np.array_equal(d["board"][:n]+800000,g["board"])
    ok=d["valid"][:n].all(1)&((d["regular"][:n]!=-1).all(1)|g["valid"].astype(bool))
    a=1 if duel else 2
    early=d["action"][:n,a,:3]
    chosen=early!=0
    first=chosen.argmax(1)
    rows=np.arange(n)
    views=d["x"][rows,a,first]
    mem=d["plan"][rows,a,first]
    base=d["x"][rows,0,first]
    assert np.array_equal(views,base)
    assert np.array_equal(mem,d["plan"][rows,0,first])
    z=outputs(views,mem) if duel else forecast(views,mem)
    turn=z["change"].mean(1)
    home=z["gate"].mean(1)
    origin=z["origin"].mean(1)
    changed=z["counter"].mean(1).reshape(n,4,3,5,5).sum(-2)
    y=d["y"]
    score=d["score"][:n,:3].astype(int)
    draw=score[:,:,0]==score[:,:,1]
    side=d["side"][:n]
    win=(score[:,:,0]>score[:,:,1])|(draw&(g["winner"][:,None]==side[:,None]))
    alarms=d["risk"][:n,:3].sum(-1)+draw*g["foul_counts"][rows,side].sum(-1)[:,None]
    # Index zero is the true state immediately before the t=36 control. Later rows are post-step, every 0.6 s.
    tape=y[:n,:3,3::4]
    t0=np.broadcast_to(d["origin"][:n,None,None,:],(n,3,1,9))
    v=np.concatenate([t0,tape[:,:,:,:9]],2)
    packed=np.concatenate((v[:,:,:,[7,8,0,1]]*1000,v[:,:,:,2:4],v[:,:,:,4:7].sum(-1,keepdims=True)),3)
    assert np.isfinite(packed[ok]).all() and np.abs(packed[ok]).max()<32760
    packed=np.rint(packed).astype("<i2")
    assert packed.shape==(n,3,141,7)
    cases=[]
    for r in np.flatnonzero(ok):
        focus=int(first[r])
        j=int(early[r,focus])
        response=None
        if j:
            idx=SLOTS[focus]
            assert np.array_equal(y[r,0,:idx],y[r,a,:idx])
            assert np.array_equal(y[r,0,idx,9:11],y[r,a,idx,9:11])
            replies=heading(y[r:r+1,[0,a],idx:idx+40])[0]
            pts=y[r,[0,a],idx:idx+40][:,[7,19,39],:2]
            guard=(pts[...,0]>=2.08)&(np.abs(pts[...,1])<.58)
            p=home[r,j-1]
            s=y[r,[0,a],idx+63,2:4].astype(int)
            margin=s[1]-s[0]
            response=dict(slot=focus,action=j,short=int(margin[0]-margin[1]),p=np.rint(1000*turn[r,j-1]).astype(int).tolist(),
                back=np.rint(p[:,1]*1000).astype(int).tolist(),leave=np.rint(p[:,2]*1000).astype(int).tolist(),
                guard=guard.astype(int).tolist(),real=replies.tolist(),pred=[origin[r].argmax(-1).tolist(),changed[r,j-1].argmax(-1).tolist()])
        def phases(u):
            vals=u.astype(int)
            return vals[np.r_[True,vals[1:]!=vals[:-1]]].tolist()
        stages=[[phases(y[r,l,t:t+64,13]) for t in SLOTS] for l in range(3)]
        cases.append(dict(phases=stages,board=int(d["board"][r]),side=int(side[r]),role=ROLES[int(d["role"][r])],
           score=score[r].tolist(),win=win[r].astype(int).tolist(),alarm=alarms[r].astype(int).tolist(),gold=int(g["winner"][r]),
           act=d["action"][r,:3].astype(int).tolist(),tape=encode(packed[r]),resp=response,
           net=a,noise=int(tag=="noise"),benefit=int(win[r,a])-int(win[r,0])))
    return cases
def main(dev):
    path=ROOT/"results/fuse294"
    paths=[ROOT/"results/shift294",ROOT/"results/duel294/deployment"]
    if dev:paths=paths[:1]
    rows=[];refs={}
    for j,p in enumerate(paths):
        for tag in ("fixed","noise"):
            if dev and not (p/tag/"gold.json").exists():continue
            rows.extend(dataset(p,tag,j==1))
            refs[str(j)+tag]=digest(p/tag/"play.json")
    rows.sort(key=lambda x:(x["net"],-int(x["resp"] is not None),-int(len(set(x["act"][x["net"]][:3]))),-x["benefit"]))
    meta=dict(sources=refs,count=len(rows),groups=[])
    for key in (2,1):
        g=[c for c in rows if c["net"]==key]
        if not g:continue
        hit=[c for c in g if c["resp"]]
        change=np.array([r["resp"]["real"] for r in hit])
        event=change[:,0]!=change[:,1]
        prob=np.array([r["resp"]["p"] for r in hit])*.001
        meta["groups"].append(dict(net=key,n=len(g),wins=np.sum([v["win"] for v in g],axis=0).tolist(),
           first=len(hit),actual=event.mean(0).tolist(),predicted=prob.mean(0).tolist(),
           brier=((event-prob)**2).mean(0).tolist(),plus=sum(r["benefit"]==1 for r in hit),minus=sum(r["benefit"]==-1 for r in hit)))
    content=(ROOT/"path294.html").read_text("utf8").replace("__ROWS__",json.dumps(rows,separators=(",",":")))
    file=path/("path_preview.html" if dev else "paths.html")
    file.write_text(content,"utf8")
    if not dev:
        meta.update(hash=digest(file),code=digest(Path(__file__)))
        target=path/"paths.json"
        if not target.exists():save(target,meta)
        else:assert read(target)==meta
    print(meta)
if __name__=="__main__":main("--development" in sys.argv)
