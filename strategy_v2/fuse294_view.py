"""Matched consequences for 105 s interference. Post-hoc diagnostic uses actual alternative outcomes, never for control."""
import sys,json
from pathlib import Path
import numpy as np
from strategy_v2.fuse294_fields import ROOT,OUT,read,digest,save,history,design,infer,select,restore,at_gate
from strategy_v2.pulse_data import directions,join
from strategy_v2.watch_metric import estimate
TAGS=("fixed","noise")
def load(tag,key):
    p=OUT/tag/(key+".npz")
    info=read(OUT/tag/"results.json")
    sha=info["proof"]["sample"] if key=="data" else info[key]
    assert digest(p)==sha
    with np.load(p) as f:return dict(f)
def prepare(tag):
    d=load(tag,"data");z=load(tag,"output");w=load(tag,"outcomes");c=load(tag,"choices")
    n=len(d["side"]);idx=np.arange(n)
    arg,fresh=history(d,True)
    after=select(infer(design(arg),restore("late")),fresh).reshape(n,3)
    route=after+3*np.arange(3)[None,:]
    assert np.array_equal(route[idx,c["whole"]//3],c["whole"])
    eligible=z["mid_eligible"]&w["valid"].all(1)
    direction=directions(d["mid_cmd"])
    guard=z["mid_gate"][:,1:,2]
    x=d["first_mm"][:,-1,:4].reshape(n,2,2)
    p=x[idx,1-d["side"]].astype(float)
    a=at_gate(np.stack((np.where(d["side"]==0,p[:,0],3000.-p[:,0]),p[:,1]-1000.),-1)*.001)
    change=direction[:,1:,2]!=direction[:,:1,2]
    held=(d["mid_x"][:,0,-1,0]<.16)&(abs(d["mid_x"][:,0,-1,1])<=.26)
    touch=(d["mid_info"][:,0,4:7,None]<d["info"][:,[0,3,6],4:7].transpose(0,2,1)).any(1)
    scores={}
    for k in ("win","points","match_alert","lead"):
        v=w[k][idx[:,None],route].astype(float)
        scores[k]=v[:,1:]-v[:,:1]
    f=z["mid_fused_gate"][:,1:,2]
    result=dict(**scores,board=d["board"],base_gate=a,held=held,eligible=eligible,change=change,gate=guard,
         flagged=(touch[:,1:]|touch[:,:1]),turn=z["mid_fused_shift"][:,1:,2],exit=f[...,2],enter=f[...,1],
         score=w["score"][idx[:,None],route],whole=c["whole"],fused=c["fused"])
    lookup=[]
    # Deliberately include errors and adverse outcomes as well as high probability successes.
    seen=set()
    def case(mask,score,kind,limit=2):
        rows=np.flatnonzero((mask&eligible[:,None]).ravel())
        picks=np.argsort(-score.ravel()[rows],kind="stable")
        for flat in rows[picks]:
            i,j=divmod(int(flat),2)
            if i in seen:continue
            seen.add(i)
            lookup.append((i,j+1,kind))
            limit-=1
            if limit==0:break
    for code,label in ((2,"诱离门区"),(1,"逼回门区")):
        prob=f[...,code]
        case((guard==code)&(scores["win"]>0),prob,label+" · 多赢")
        case((guard==code)&(scores["win"]<0),prob,label+" · 丢胜")
        case((guard==code)&(scores["win"]==0),prob,label+" · 未改胜负")
        case(guard!=code,prob,label+" · 预判落空")
    case((~change)&(scores["win"]>0),result["turn"],"指令方向相同 · 多赢")
    case(change&(scores["win"]<0),result["turn"],"改向 · 丢胜")
    def pack(i,j,label):
        # Normalize longitudinal axis only, aligning own goal on the left.
        def mm(u):
            u=u.reshape(-1,34,2).astype(int)
            if d["side"][i]==1:
                u[:,:,0]=3000-u[:,:,0]
                u[:,[0,1]]=u[:,[1,0]]
            return u.reshape(len(u),68).tolist()
        rec=dict(board=int(d["board"][i]),team=int(d["side"][i]),role=int(d["role"][i]),tag=tag,focus=j,label=label,
            initial=mm(d["first_mm"][i,-1])[0],owner=(d["color"][i]==d["side"][i]+1).astype(int).tolist(),value=d["value"][i].tolist(),
            branches=[mm(u) for u in d["mid_mm"][i]],leaves=[mm(u) for u in d["mm"][i,:9]],
            feedback=after[i].tolist(),score=w["score"][i,:9].tolist(),gold=int(w["gold"][i]),
            win=w["win"][i,:9].astype(int).tolist(),alarm=w["match_alert"][i,:9].astype(int).tolist(),
            actual=direction[i].tolist(),natural=z["mid_natural"][i].tolist(),
            gates=z["mid_fused_gate"][i].tolist(),turns=z["mid_fused_shift"][i].tolist(),
            path=int(c["fused"][i]),original=int(c["whole"][i]),tentative=int(z["mid_next"][i]))
        assert all(len(t)==10 for t in rec["branches"]) and all(len(t)==15 for t in rec["leaves"])
        return rec
    return result,[pack(*item) for item in lookup]

def summary(d):
    rows={}
    use=np.broadcast_to(d["eligible"][:,None],d["gate"].shape)
    def group(name,m):
        m=use&m
        entry=dict(n=int(m.sum()),starts=int(m.any(1).sum()),changed=int((m&d["change"]).sum()),
            enter=int((m&(d["gate"]==1)).sum()),exit=int((m&(d["gate"]==2)).sum()),
            added=int((m&(d["win"]>0)).sum()),lost=int((m&(d["win"]<0)).sum()),
            alert_in_window=int((m&d["flagged"]).sum()))
        cols=dict(count=m.sum(1),total=use.sum(1))
        for k in ("win","points","lead","match_alert"):cols[k]=(m*d[k]).sum(1)
        entry["effects"]=estimate(d["board"],cols)
        rows[name]=entry
    group("all",use)
    group("changed",d["change"]);group("same",~d["change"])
    for k,code in (("exit",2),("enter",1)):
        group(k,d["gate"]==code)
        group(k+"_no_flags",(d["gate"]==code)&~d["flagged"])
        base=d["base_gate"][:,None] if code==2 else ~d["base_gate"][:,None]
        group(k+"_cross",base&(d["gate"]==code))
        for act in (0,1):
            group(k+"_"+str(act+1),(d["gate"]==code)&(np.arange(2)[None]==act))
    for name in ("exit","enter","turn"):
        # Highest decile defined by forecasts only, without selecting on outcomes.
        ids=np.flatnonzero(use.ravel())
        high=ids[np.argsort(-d[name].ravel()[ids],kind="stable")[:len(ids)//10]]
        s=np.zeros(use.size,bool);s[high]=True
        group(name+"_high",s.reshape(use.shape))
    for i,name in enumerate(("clear","deliver")):
        group(name,(np.arange(2)[None]==i))
        group(name+"_from_home",d["held"][:,None]&(np.arange(2)[None]==i))
    return rows
def build(dev=False):
    tags=TAGS[:1] if dev else TAGS
    groups=[prepare(k) for k in tags]
    d=join([g[0] for g in groups])
    q=summary(d)
    records=sum([g[1] for g in groups],[])
    payload=dict(roles=read(OUT/"design.json")["roles"],examples=records,summary=q)
    content=(ROOT/"fuse294_view.html").read_text("utf8").replace("__DATA__",json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False))
    page=OUT/("preview.html" if dev else "review.html")
    page.write_text(content,"utf8")
    if not dev:
        result=dict(sha=digest(page),script=digest(Path(__file__)),count=len(records),summary=q)
        doc=OUT/"consequences.json"
        if doc.exists():assert read(doc)==result
        else:save(doc,result)
    print(len(records),{k:(q[k]["n"],q[k]["added"],q[k]["lost"]) for k in ("all","changed","exit","enter")})
if __name__=="__main__":build("--development" in sys.argv)
