"""CPU-only validation for G19 sample sessions, including rejected and missed inputs."""
from pathlib import Path
import json,sys,copy
from time import perf_counter
import numpy as np
from strategy_v2.g19_online import Session,examples,OUT
from strategy_v2.g19_run import load,put,sha,TAGS,read

def record(d,i):
    key=str(d["board"][i])+"-"+str(int(d["role"][i]))+"-"+str(int(d["side"][i]))
    route=int(d["route"][i])
    frames=[]
    expect=[]
    for t in (20,24,32):
        f=dict(tick=t,side=int(d["side"][i]),clock="sim_ticks",match=key,active=bool(d["active"][i,t]),
               ticks=list(range(t-5,t+1)),asof=t)
        frames.append(f)
        if not f["active"]:
            expect.append(["ended",-1])
            break
        x=d["obs"][i,t-20:t-14]
        f.update(local=x.tolist(),own=d["cmd"][i,t-5:t,0].tolist())
        if t==20 or (t==24 and route!=20):
            f.update(tracks=d["tracks"][i,t-20:t-14].tolist(),state=d["state"][i,int(t==24)].tolist())
            expect.append(["route",int(d["skill"][i,t,0]) if route==t else -1])
            if t==24 or (d["offered"][i]==20 and route!=20):break
        else:
            if t==24:f.update(confirmed_skill=int(d["skill"][i,20,0]))
            else:f.update(confirmed_action=int(d["action"][i,0]))
            expect.append(["plan" if t==24 else "recheck",int(d["request"][i,int(t==32)])])
    return dict(frames=frames,expected=expect)
def exercise(session,item):
    session.reset();matched=[];ms=[]
    for f in item["frames"]:
        start=perf_counter()
        r=session.feed(f)
        ms.append((f["tick"],1000*(perf_counter()-start)))
        assert not r["executed"]
        if r["status"]=="ended":matched.append(["ended",-1])
        elif r["stage"]=="route":
            skill=r["route"]["skill"]
            matched.append(["route",skill if skill is not None else -1])
        else:matched.append([r["stage"],r["advice"]["recommend"]])
    assert session.closed and matched==item["expected"],(matched,item["expected"],f["match"])
    return ms
def negative(session,items):
    item=next(v for v in items if len(v["frames"])==3 and v["frames"][-1]["active"])
    def fail(key,t,value):
        data=copy.deepcopy(item["frames"])
        data[t][key]=value
        session.reset()
        for f in data[:t]:session.feed(f)
        try:session.feed(data[t])
        except (ValueError,TypeError,KeyError):pass
        else:raise ValueError("accepted "+key)
        assert session.closed
        try:session.feed(item["frames"][t])
        except ValueError:pass
        else:raise ValueError("accepted reuse")
    fail("ticks",1,[19,20,22,22,23,24]);fail("asof",1,25)
    fail("confirmed_action",2,4);fail("confirmed_skill",1,-1)
    fail("clock",2,"other");fail("match",1,"elsewhere");fail("side",2,3)
    fail("active",0,1);fail("local",1,np.full((6,28),np.nan));fail("own",2,np.ones((5,2))*600)
    stale=copy.deepcopy(item["frames"])
    stale[1]["local"][-1][11]=0.
    session.reset();session.feed(stale[0]);r=session.feed(stale[1])
    assert r["status"]=="stale" and not r["advice"]["recommend"]
def run(capture=False):
    session=Session()
    if capture:
        examples_={};ms=[];counts={}
        for tag in TAGS:
            d=load(tag,"model",False)
            for i in range(len(d["board"])):
                item=record(d,i)
                ms.extend(exercise(session,item))
                path=int(d["route"][i])
                label=(str(path)+"-"+str(int(d["request"][i,0]))+str(int(d["request"][i,1]))+"-"+
                       str(int(d["side"][i]))+"-"+str(item["expected"][-1][0]))
                counts[label]=counts.get(label,0)+1
                if label not in examples_:examples_[label]=item
        out=sorted(examples_.values(),key=lambda d:(-len(d["frames"]),-int(d["frames"][-1]["active"]),
                   -int(d["expected"][-1][1]>0),d["frames"][0]["match"]))
        put(OUT/"examples.json",out)
        m=np.asarray(ms)
        results=dict(total=sum(counts.values()),classes=counts,examples=len(out),queries=len(ms),
            latency={str(t):np.percentile(m[m[:,0]==t,1],[50,95,99]).tolist() for t in (20,24,32)},
            code=sha(Path(__file__)),runtime=sha(ROOT/"g19_online.py"),bundle=sha(OUT/"examples.json"))
        if not (OUT/"sessions.json").exists():put(OUT/"sessions.json",results)
        print("streams",results["total"],len(ms),results["latency"])
    info=read(OUT/"sessions.json")
    assert info["runtime"]==sha(ROOT/"g19_online.py") and info["bundle"]==sha(OUT/"examples.json")
    items=examples()
    for item in items:exercise(session,item)
    negative(session,items)
    print("verified",len(items),"examples, 10 invalid streams, stale tracking")
ROOT=Path(__file__).parent
if __name__=="__main__":run("--capture" in sys.argv)
