"""Generate a local seven-branch viewer. Only recorded points and decisions are shown."""
import json,sys
import numpy as np
from strategy_v2.lanes_report import check,OUT,read,digest,ROOT,ROSTER
from strategy_v2.lanes_live import Lanes
from strategy_v2.lanes_motion import update,pos

def pack(tag,meta):
    d,proof=check(tag,False)
    for k,v in proof.items():assert v==meta[k]
    valid=d["valid"].all(1)
    triggered=d["eligible"]&(d["role"]<8)
    diff=d["win"][:,3]!=d["win"][:,5]
    active=(d["choice"][:,5]>0).any(1)
    turn=(d["turn"][:,5,:,8]!=d["turn"][:,5,:,9]).any(1)
    scope=np.flatnonzero(valid&(triggered|diff|turn|active))
    net=Lanes(OUT/"model")
    x=d["x"][scope]
    style=np.stack([net.profile(x[:,:t]) for t in (21,51,101,151,171)],1)
    examples=[]
    for n,i in enumerate(scope):
        def val(k):return d[k][i]
        def r(q):return q.astype(float).round(4).tolist()
        def mm(q):return (q*1000).round().astype(int)
        def pm(q):return (q*10000).round().astype(int)
        local=val("local")
        xy=local[:,:,:4].round().astype(int)
        if val("side")==1:xy[:,:,[0,2]]=3000-xy[:,:,[0,2]]
        w,p=val("weight"),val("paths")
        origin=val("turn")[:,1,2:7]
        actual=val("action")
        q=update(np,w[actual],p[actual],pos(np,origin,np.repeat(val("side"),7)))
        valid_k=(origin[:,0]>=0)&(origin[:,4]>=0)&(origin[:,4]<.45)
        q=np.where(valid_k[:,None],q,w[actual])
        pred=mm(p);pred[:,:,:,1]+=1000
        examples.append(dict(tag=tag,id=int(val("board")),side=int(val("side")),role=ROSTER[val("role")],
            ext=bool(val("role")<8),trig=bool(triggered[i]),steer=bool(active[i]),flip=bool(turn[i]),
            action=actual.tolist(),option=val("option").tolist(),second=val("second").tolist(),
            # command vectors in source units m/s -> mm/s, field x is mirrored for white.
            raw=(mm(local[:,:,7:11])*np.array([1-2*val("side"),1,1-2*val("side"),1])).tolist(),
            choice=val("choice").tolist(),xy=xy.tolist(),code=val("sequence").tolist(),
            edges=mm(val("edge")).tolist(),win=val("win").astype(int).tolist(),score=val("score").tolist(),
            alert=val("alert").astype(int).tolist(),events=val("events").astype(int).tolist(),
            start=val("base")[2:4].astype(int).tolist(),before=pm(w).tolist(),after=pm(q).tolist(),
            points=pred.tolist(),prob=pm(style[n]).tolist(),sign=r(val("turn")[:, :,8:11]),
            changed=pm(val("change")).tolist(),natural=pm(val("command")).tolist(),
            measured=val("estimate_dir").tolist(),valid=valid_k.tolist()))
    return examples
def run(tags):
    suffix="" if len(tags)==2 else tags[0]+"_"
    ref=read(OUT/(suffix+"audit.json"))
    examples=sum([pack(k,ref[k]["meta"]) for k in tags],[])
    examples.sort(key=lambda e:(not e["flip"],not e["trig"],e["win"][3]==e["win"][5],e["id"]))
    assert sum(v["trig"] for v in examples)==ref["all"]["original"]["n"]
    assert sum(v["win"][5] for v in examples if v["trig"])==ref["all"]["original"]["plans"]["guided"]["win"]
    stats=ref["all"]["external"]
    summary=dict(total=stats["n"],led=stats["plans"]["guided"],base=stats["plans"]["replan"],
            effect=stats["paired"]["guided_win"],alerts=stats["paired"]["guided_alert"],
            turn=stats["any_flip"],arms=stats["plans"])
    payload=dict(rows=examples,totals=summary,roles=ROSTER)
    html=(ROOT/"lanes_review.html").read_text("utf8").replace("/*DATA*/",json.dumps(payload,ensure_ascii=False,separators=(",",":")))
    (OUT/(suffix+"review.html")).write_text(html,"utf8")
    print(len(examples),len(html))
if __name__=="__main__":run(sys.argv[1:] or ["fast","var"])
