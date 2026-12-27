"""Raw G18 verification and clustered pure-win counting. No CUDA, no downstream policy selection."""
from io import StringIO
import csv
import numpy as np
from strategy_v2.g18_run import (ROOT,OUT,SEEDS,N,KEEP,LAYOUTS,ARMS,LOCK,read,put,check,sha,ordered,BOOT,BSEED)
from strategy_v2.g18_live import Adviser,HORIZONS
from strategy_v2.g18_data import join,outcomes
from strategy_v2.stable294_gold_eval import scored,compare_bits


def load(tag,arm,protocol):
    path=OUT/(tag+"_"+arm+".npz")
    meta=read(path.with_suffix(".json"))
    check((meta["protocol"],meta["engine"],meta["tag"],meta["arm"],meta["order"],meta["digest"])==
          (protocol,sha(OUT/"engine.json"),tag,arm,ordered(tag).index(arm),sha(path)),"Manifest")
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    i=np.arange(N)
    check(np.array_equal(z["side"],i%2) and np.array_equal(z["role"],i//(2*LAYOUTS)),"Roles")
    check(np.array_equal(z["board"],SEEDS[tag]+(i//2)%LAYOUTS),"Seeds")
    check(np.array_equal(z["sensors"],np.stack((i%2,1-i%2),1)),"Sensor assignment")
    for k in ("q0","colors","values","params","delay"):
        q=z[k].reshape(4,LAYOUTS,2,-1)
        check((q==q[:1,:,:1]).all() and np.isfinite(q).all(),"Within-board mismatch "+k)
    check((np.ptp(z["params"][:,0])>0)==(tag=="noise"),"DR")
    check(np.array_equal(z["q0"],z["qpos"][:,0]),"Initial state")
    check(len(np.unique(z["q0"],axis=0))==LAYOUTS,"Layout count")
    check(z["active"].shape==(N,400) and z["qpos"].shape==(N,400,100),"Horizon")
    check(z["cmd"].shape==(N,400,2,2) and z["skill"].shape==(N,400,2),"Commands")
    check(int(z["valid"].sum())==meta["valid"] and np.array_equal(z["valid"],z["health"]==0),"Health")
    check(z["peaks"].tolist()==meta["peaks"],"Capacity trace")
    nc,nr,bits=meta["peaks"]
    bounded=0<=nc<N*192 and 0<=nr<768 and not bits&~1536
    active=z["active"]
    t=z["gold_time"]
    valid=z["valid"].astype(bool)
    check(np.isfinite(t).all() and ((t>=0.)&(t<=60.00001)).all(),"Time")
    check(np.array_equal(active[valid],((t[:,None]>.15*np.arange(400)+.0005)|(t[:,None]==0.))[valid]),"First-goal time")
    for k in ("qpos","cmd","skill","tracks","local","settled_q"):
        check(np.isfinite(z[k]).all(),"NaN "+k)
    points=scored(z["settled_q"][:,4:].reshape(N,32,3),z["colors"],z["values"])
    mask=(points[:,0]>0)+2*(points[:,1]>0)
    winner=np.where((mask==1)|(mask==2),mask-1,-1)
    for key,val in (("score",points),("gold_mask",mask),("winner",winner)):
        check(np.array_equal(z[key][valid],val[valid]),"Terminal "+key)
    check(np.array_equal(mask[valid]>0,t[valid]>0),"Gold winner time")
    for start in range(0,N,48):
        s=slice(start,start+48)
        pos=z["qpos"][s,:,4:].reshape(48,400,32,3)
        goals=scored(pos,z["colors"][s,None],z["values"][s,None]).any(2)
        check(not (goals&active[s]&valid[s,None]).any(),"Preexisting goal")
    check((z["foul_counts"]>=0).all(),"Bad risk")
    check(np.isin(z["route"],[0,20,24]).all() and (z["route"]>0).sum()==meta["requested"],"Requests")
    if arm.startswith("ppo"):
        check(not (z["route"].any() or z["estimate"].any()),"PPO changed")
    return z,dict(**meta,bounded=bool(bounded))


def replay(a,b):
    bits=np.zeros(N,bool)
    counts={}
    keys=("board","side","role","params","delay","sensors","qpos","cmd","skill","active","state",
          "tracks","local","score","winner","valid","health","foul_counts","gold_time","skill_usage","gold_mask","settled_q",
          "estimate","route","offered","fast","response","expected")
    for key in keys:
        if key not in a:
            continue
        x,y=a[key],b[key]
        check(x.shape==y.shape and x.dtype==y.dtype,"Repeat shape "+key)
        raw=lambda v:np.ascontiguousarray(v).view(np.uint8).reshape(len(v),-1)
        changed=np.zeros(N,bool)
        for start in range(0,N,64):
            sl=slice(start,start+64)
            changed[sl]=(raw(x[sl])!=raw(y[sl])).any(1)
        counts[key]=int(changed.sum())
        bits|=changed
    return bits,counts


def causal(a,b):
    for k in ("board","role","side","colors","values","q0","params","delay","sensors"):
        check(compare_bits(a[k],b[k]),"Different resets "+k)
    # Rebuild the full pre-intervention decision on the original PPO history with fresh adviser memory.
    m=Adviser(N)
    for j,t in enumerate((20,24)):
        ids=slice(4*j,4*j+6)
        use,skill,_=m.advise(t,a["local"][:,ids],a["tracks"][:,ids],a["cmd"][:,t-5:t,0],
               a["side"],a["state"][:,j],a["active"][:,t],m.taken>0)
        check(np.array_equal(use,b["route"]==t),"Causal timing")
        check(np.array_equal(skill[use],b["skill"][use,t,0]),"Requested option not active")
        check(np.array_equal(a["cmd"][use,t,1],b["cmd"][use,t,1]),"Same-tick rival changed")
    for key in ("offered","response","expected","fast"):
        check(np.array_equal(b[key],getattr(m,key)),"Causal model reconstruction "+key)
    for stage in (0,20,24):
        indices=np.flatnonzero(b["route"]==stage)
        stop=stage or 400
        for start in range(0,len(indices),48):
            g=indices[start:start+48]
            for key,end in (("qpos",stop+1),("active",stop+1),("cmd",stop),("skill",stop),
                            ("local",stop-14),("tracks",stop-14),("state",1 if stop==20 else 2)):
                check(compare_bits(a[key][g,:end],b[key][g,:end]),"Pre-request drift "+key)
        if stage==0:
            for key in ("score","winner","valid","health","foul_counts","gold_time","skill_usage","settled_q","gold_mask"):
                check(compare_bits(a[key][indices],b[key][indices]),"Pass drift "+key)


def batch(tag,protocol):
    traces=[]
    evidence={}
    drift=[]
    for arm in ("ppo","g18"):
        a,evidence[arm]=load(tag,arm,protocol)
        other=arm+"_repeat"
        b,evidence[other]=load(tag,other,protocol)
        flag,fields=replay(a,b)
        drift.append(flag)
        evidence[arm]["difference"]=fields
        evidence[arm]["repeat_wins"]=int((b["winner"]==b["side"]).sum())
        evidence[arm]["repeat_flagged"]=int(b["foul_counts"][np.arange(N),a["side"]].any(1).sum())
        traces.append(a)
        del b
    a,b=traces
    causal(a,b)
    data=outcomes(a,b,a["side"],np.maximum(b["route"],20),0)
    data.update({k:b[k] for k in ("side","board","role","route","offered","response","expected","fast")})
    data.update(noise=np.full(N,int(tag=="noise")),drift=np.column_stack(drift),
        valid=np.column_stack((a["valid"],b["valid"])).astype(bool),
        time=np.column_stack((a["gold_time"],b["gold_time"])),winner=np.column_stack((a["winner"],b["winner"])))
    return data,evidence


def stats(d,full=True):
    board=d["board"]
    n=len(board)
    valid=d["valid"].all(1)
    masks={"all":np.ones(n,bool),"fixed":d["noise"]==0,"noise":d["noise"]==1,"red":d["side"]==0,"white":d["side"]==1,
           **{k:d["role"]==i for i,k in enumerate(KEEP)}}
    groups={}
    b,index=np.unique(board,return_inverse=True)
    check(len(b)==2*LAYOUTS and np.all(np.bincount(index)==8),"Balanced board replication")
    rng=np.random.default_rng(BSEED)
    picks=np.column_stack([rng.integers(0,LAYOUTS,size=(BOOT,LAYOUTS))+i*LAYOUTS for i in range(2)])
    for key,m in masks.items():
        k=m&valid
        row=dict(n=int(k.sum()),scheduled=int(m.sum()),offers=int((k&(d["offered"]>0)).sum()),
                 early=int((k&(d["route"]==20)).sum()),late=int((k&(d["route"]==24)).sum()))
        for field in ("wins","flags"):
            w=d[field].astype(np.int64)
            diff=(w[:,1]-w[:,0])*k
            count=np.bincount(index,weights=k,minlength=len(b))
            per=np.bincount(index,weights=diff,minlength=len(b))
            denom=count[picks].sum(1)
            change=per[picks].sum(1)
            ok=denom>0
            check(bool(ok.any()),"No paired observations")
            ci=np.percentile(100.*change[ok]/denom[ok],[2.5,97.5])
            row[field]=dict(totals=w[k].sum(0).tolist(),plus=int((diff>0).sum()),minus=int((diff<0).sum()),
                net=int(diff.sum()),pp=round(100.*float(diff.sum())/k.sum(),6),ci=np.round(ci,6).tolist())
        groups[key]=row
    main=groups["all"]
    paired=dict(total=n,groups=groups,drift=d["drift"].sum(0).astype(int).tolist(),
        free_pass=int((d["route"]==0).sum()),rejected=int(((d["route"]==0)&(d["offered"]>0)).sum()))
    thresholds=dict(complete=bool(valid.all()),repeat=not bool(d["drift"].any()),capacity=bool(full),
        interval=main["wins"]["ci"][0]>0,flags=main["flags"]["net"]<=0,
        strata=all(groups[k]["wins"]["net"]>0 for k in ("fixed","noise","red","white")))
    paired.update(criteria=thresholds,review=all(thresholds.values()))
    return paired


def csv_bytes(d):
    buffer=StringIO(newline="")
    for i in range(len(d["board"])):
        row=dict(board=d["board"][i],domain=("fixed","noise")[d["noise"][i]],side=d["side"][i],role=KEEP[d["role"][i]],
                 offered=d["offered"][i],taken=d["route"][i],fast=d["fast"][i])
        for j,arm in enumerate(("ppo","g18")):
            for f in ("wins","flags","winner","time","valid","drift"):
                value=d[f][i,j]
                row[arm+"_"+f]=float(value) if f=="time" else int(value)
        for j,name in enumerate(("delta","risk","gain","loss","add","clear")):
            row["predicted_"+name]=float(d["expected"][i,j]) if row["offered"] else ""
        if i==0:
            writer=csv.DictWriter(buffer,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def evaluate(protocol):
    engine=read(OUT/"engine.json")
    check(engine["guarded_version"]==1 and engine["geometry"]==read(LOCK)["geometry"],"Guarded runtime")
    check(all(h==sha(ROOT/(name+".py")) for name,h in engine["modules"].items()),"Guarded source")
    parts=[]
    proof={}
    for tag in SEEDS:
        part,proof[tag]=batch(tag,protocol)
        parts.append(part)
        print("verified",tag,"repeat drift",part["drift"].sum(0),flush=True)
    d=join(parts)
    good=all(x["bounded"] and x["valid"]==N for tag in proof.values() for x in tag.values())
    s=stats(d,good)
    put(OUT/"pairs.csv",csv_bytes(d))
    s.update(proof=proof,protocol=protocol,engine=sha(OUT/"engine.json"),rows=sha(OUT/"pairs.csv"))
    put(OUT/"report.json",s)
    from strategy_v2.g18_report import publish
    publish(d,s)
    print("G18",s["groups"]["all"],s["criteria"])
