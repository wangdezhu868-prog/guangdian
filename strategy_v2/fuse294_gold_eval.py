"""Audit complete PPO and G18 gold rollouts, then link to each selected regulation path by the full primary key."""
import csv
from io import StringIO
import numpy as np
from strategy_v2.fuse294_gold import (OUT,SRC,ROOT,SEEDS,BASE,N,LAYOUTS,PLANS,KEYS,KEEP,RNG,BOOT,old,check,read,put,sha,LOCK)
from strategy_v2.g18_eval import causal
from strategy_v2.g18_data import join
from strategy_v2.stable294_gold_eval import scored


def trajectory(tag,protocol):
    source=old(tag)
    proof={}
    records=[]
    for j,arm in enumerate(("ppo","g18")):
        path=OUT/(tag+"_"+arm+".npz")
        m=read(path.with_suffix(".json"))
        check((m["tag"],m["arm"],m["protocol"],m["order"],m["engine"],m["digest"])==
            (tag,arm,protocol,j,sha(OUT/"engine.json"),sha(path)),"Archive provenance")
        with np.load(path,allow_pickle=False) as z:
            a=dict(z)
        i=np.arange(N)
        check(np.array_equal(a["side"],i%2) and np.array_equal(a["role"],i//192),"Role and side")
        check(np.array_equal(a["board"],SEEDS[tag]+(i//2)%96),"Gold identity")
        check(np.array_equal(a["sensors"],np.stack([i%2,1-i%2],1)),"Wrong sensing")
        for k in ("q0","colors","values","params","delay"):
            x=a[k].reshape(8,96,2,-1)
            check(np.isfinite(x).all() and (x==x[:1,:,:1]).all(),"Mismatched board "+k)
        check((np.ptp(a["params"][:,0])>0)==(tag=="noise"),"Physics domain")
        check(a["peaks"].tolist()==m["peaks"],"Peak metadata")
        nc,nr,bits=m["peaks"]
        check(0<=nc<192*N and 0<=nr<768 and not bits&~1536,"Capacity alert")
        check(a["valid"].all() and not a["health"].any() and m["valid"]==N,"Invalid gold blocks inference")
        check(a["qpos"].shape==(N,400,100) and a["cmd"].shape==(N,400,2,2),"Horizon")
        for k in ("cmd","qpos","local","state","tracks","settled_q"):
            check(np.isfinite(a[k]).all(),"Nonfinite "+k)
        check(np.array_equal(a["qpos"][:,0],a["q0"]),"First pose")
        ts=a["gold_time"]
        check(((ts>=0)&(ts<=60.0001)).all(),"First score time")
        check(np.array_equal(a["active"],(ts[:,None]==0.)|(ts[:,None]>.15*np.arange(400)+.0005)),"Terminal activity")
        points=scored(a["settled_q"][:,4:].reshape(N,32,3),a["colors"],a["values"])
        mask=(points[:,0]>0)+2*(points[:,1]>0)
        win=np.where((mask==1)|(mask==2),mask-1,-1)
        check(np.array_equal(win,a["winner"]) and np.array_equal(points,a["score"]),"Score")
        check(np.array_equal(mask,a["gold_mask"]) and np.array_equal(ts>0,mask>0),"Simultaneous first event")
        for start in range(0,N,48):
            s=slice(start,start+48)
            q=a["qpos"][s,:,4:].reshape(48,400,32,3)
            hit=scored(q,a["colors"][s,None],a["values"][s,None]).any(-1)
            check(not (hit&a["active"][s]).any(),"Scored during active observations")
        drift={k:int((a[k]!=source[k]).reshape(N,-1).any(1).sum()) for k in KEYS}
        check(m["reference_diff"]==drift,"Saved drift mismatch")
        if arm=="ppo":
            check(not any(drift.values()) and not a["route"].any(),"PPO replay changed")
        same={}
        for group in ((0,3,5),(4,6,7)):
            for k in (*KEYS,"settled_q","qpos","cmd","skill","route"):
                x=a[k].reshape(8,192,-1)
                for c in group[1:]:
                    same.setdefault(KEEP[c],{})[k]=int((x[c]!=x[group[0]]).any(1).sum())
        proof[arm]=dict(**m,alias_differences=same)
        records.append(a)
    # Reuse the G18 audit in 768-world chunks. No resimulation or in-place editing of original files.
    for start in (0,768):
        part=[{k:v[start:start+768] for k,v in z.items() if k!="peaks"} for z in records]
        causal(*part)
    return gold(tag,*records),proof


def gold(tag,a,b):
    i=np.arange(N)
    side=i%2
    row=dict(board=BASE[tag]+i//2%96,gold_board=SEEDS[tag]+i//2%96,role=i//192,side=side,
             noise=np.full(N,int(tag=="noise")),offered=b.get("offered",np.zeros(N,int)),route=b.get("route",np.zeros(N,int)))
    for arm,z in (("ppo",a),("g18",b)):
        warn=z["foul_counts"][i,side].sum(1)
        row.update({arm+"_win":z["winner"]==side,arm+"_winner":z["winner"],arm+"_warn":warn,
                    arm+"_time":z["gold_time"],arm+"_alert":warn>0,arm+"_own":z["score"][i,side],
                    arm+"_rival":z["score"][i,1-side]})
    return row


def regular(tag,r):
    folder=SRC/tag
    m=read(folder/"manifest.json")
    info=read(folder/"results.json")
    check((m["roles"][:8],m["seed"],m["layouts"],m["dr"],m["plan"])==
          (list(KEEP),BASE[tag],96,tag=="noise",sha(SRC/"design.json")),"Original schedule")
    check(info["proof"]["sample"]==m["sha"]==sha(folder/"data.npz"),"Regular raw file")
    check(not any(info["proof"]["replay"].values()),"Regulation drift")
    for name in ("choices","outcomes","output"):
        check(sha(folder/(name+".npz"))==info[name],"Prior output "+name)
    with np.load(folder/"choices.npz",allow_pickle=False) as f:
        plans={k:f[k][:N] for k in PLANS}
    with np.load(folder/"outcomes.npz",allow_pickle=False) as f:
        d={k:f[k][:N] for k in f.files}
    with np.load(folder/"data.npz",allow_pickle=False) as f:
        for k in ("board","role","side","score","regular","risk","points"):
            check(np.array_equal(f[k][:N],d[k]),"Archived outcomes "+k)
        check(np.array_equal(d["valid"],f["points"][:N]>=0),"Regular health")
        check(not (f["health"][:N][d["valid"]]!=0).any(),"Regular solver")
        points=scored(f["final"][:N],f["color"][:N,None],f["value"][:N,None])
        ours=np.where(r["side"][:,None,None]==0,points,points[:,:,::-1])
        check(np.array_equal(ours[d["valid"]],d["score"][d["valid"]]),"Terminal board scoring")
        for k in ("board","role","side"):
            check(np.array_equal(d[k],r[k]),"Link by board, role, side")
    check(np.all(d["gold_ok"]) and np.array_equal(d["gold"],r["ppo_winner"]),"Prior gold assignment")
    check(np.array_equal(d["gold_fouls"].sum(1),r["ppo_warn"]),"Previous gold risk")
    i=np.arange(N)
    r["all_valid"]=d["valid"].all(1)
    for name,choice in plans.items():
        idx=i,choice
        check(((choice>=0)&(choice<9)).all() and np.array_equal(d["sequence"][idx],9*d["first"]+choice),"Selection")
        valid=d["valid"][idx]
        points=d["score"][idx]
        lead=points[:,0]-points[:,1]
        tie=valid&(lead==0)
        reg=valid&(lead>0)
        warn=d["risk"][idx].sum(1)
        p=name+"_"
        r.update({p+"valid":valid,p+"reg":reg,p+"draw":tie,p+"path":choice,p+"own":points[:,0],
                  p+"rival":points[:,1],p+"warn":warn,p+"post102":d["alert"][idx]})
        for k in ("ppo","g18"):
            t=p+k+"_"
            r[t+"win"]=reg|(tie&r[k+"_win"])
            r[t+"warn"]=warn+tie*r[k+"_warn"]
            r[t+"alert"]=r[t+"warn"]>0
            if k=="ppo":
                for now,prior in (("win","win"),("warn","match_warnings"),("alert","match_alert")):
                    check(np.array_equal(r[t+now][valid],d[prior][idx][valid]),"Original full match "+name)
    return r


def summary(d):
    n=len(d["board"])
    check(n==2*N,"Expected both domains")
    idx=np.unique(d["board"],return_inverse=True)[1]
    check(np.array_equal(np.bincount(idx),np.full(192,16)),"Board balance")
    rng=np.random.default_rng(RNG)
    cnt=np.zeros((BOOT,192),np.float32)
    for j in range(2):
        pick=rng.integers(0,96,size=(BOOT,96))+j*96
        np.add.at(cnt,(np.arange(BOOT)[:,None],pick),1)
    groups={"all":np.ones(n,bool),"fixed":d["noise"]==0,"noise":d["noise"]==1,"red":d["side"]==0,"white":d["side"]==1,
            "common":d["whole_valid"]&d["mean_gate_valid"]&d["fused_valid"],"all_ten":d["all_valid"],
            "distinct_gold":np.isin(d["role"],[1,2,3,4]),**{r:d["role"]==j for j,r in enumerate(KEEP)}}
    values={}
    raw=[]
    def contrast(label,group,scope,mask,left,right):
        k=scope&mask
        entry=dict(total=int(scope.sum()),n=int(k.sum()),missing=int((scope&~mask).sum()))
        for outcome in ("win","alert"):
            a,b=[d[p+"_"+outcome].astype(int) for p in (left,right)]
            diff=(b-a)*k
            slot=dict(totals=[int(a[k].sum()),int(b[k].sum())],net=int(diff.sum()),
                plus=int((diff>0).sum()),minus=int((diff<0).sum()),pp=round(100.*float(diff.sum())/max(1,int(k.sum())),6))
            if outcome=="win":
                slot["missing_bounds"]=[slot["net"]-entry["missing"],slot["net"]+entry["missing"]]
            per=np.zeros((192,2),np.float32)
            np.add.at(per,idx,np.column_stack((k,diff)))
            raw.append((per,slot))
            entry[outcome]=slot
        values.setdefault(label,{})[group]=entry
        return entry
    all_rows=groups["all"]
    for key,scope in groups.items():
        if key not in ("common","all_ten"):
            contrast("gold",key,scope,all_rows,"ppo","g18")
        if key=="distinct_gold":
            continue
        for plan,label in zip(PLANS,("primary","secondary","exploratory")):
            a,b="whole",plan
            valid=d["whole_valid"]&d[b+"_valid"]
            q=contrast(label,key,scope,valid,"whole_ppo",b+"_g18")
            k=scope&valid
            addon={
                "direct":[int(d[x+"_reg"][k].sum()) for x in (a,b)],
                "draw":[int(d[x+"_draw"][k].sum()) for x in (a,b)],
                "post102":[int(d[x+"_post102"][k].sum()) for x in (a,b)],
                "gold_wins":[int((d[x+"_draw"]&d[y+"_win"]&k).sum()) for x,y in ((a,"ppo"),(b,"g18"))],
                "gold_only":int(((d["g18_win"].astype(int)-d["ppo_win"])*d[b+"_draw"]*k).sum()),
                "reg_only":int(((d[b+"_ppo_win"].astype(int)-d["whole_ppo_win"])*k).sum())}
            q.update(addon)
            check(q["gold_only"]+q["reg_only"]==q["win"]["net"],"Additive decomposition")
            check((np.array(q["direct"])+q["gold_wins"]).tolist()==q["win"]["totals"],"Direct or gold")
            within=contrast(plan+"_gold_substitution",key,scope,d[b+"_valid"],b+"_ppo",b+"_g18")
            draw=contrast(plan+"_draw",key,scope&d[b+"_draw"],all_rows,"ppo","g18")
            check(within["win"]["net"]==draw["win"]["net"],"Only ties change")
    for start in range(0,len(raw),16):
        items=raw[start:start+16]
        totals=(cnt@np.column_stack([x for x,s in items])).reshape(BOOT,len(items),2)
        for j,(_,entry) in enumerate(items):
            use=totals[:,j,0]>0
            ratio=100.*totals[use,j,1].astype(float)/totals[use,j,0]
            entry["ci"]=np.round(np.percentile(ratio,[2.5,97.5]),6).tolist() if len(ratio) else None
    phase={}
    for b in ("gold",*PLANS):
        k=all_rows if b=="gold" else d[b+"_draw"]
        flag=d["g18_alert"].astype(int)-d["ppo_alert"]
        win=d["g18_win"].astype(int)-d["ppo_win"]
        phase[b]={}
        for name,m in (("unchanged",d["offered"]==0),("veto",(d["offered"]>0)&(d["route"]==0)),
                       ("early",d["route"]==20),("late",d["route"]==24)):
            x=m&k
            phase[b][name]=dict(n=int(x.sum()),gain=int((win[x]>0).sum()),loss=int((win[x]<0).sum()),
                                net=int(win[x].sum()),gold_alert=int(flag[x].sum()))
            if name in ("unchanged","veto"):
                check(not win[x].any() and not flag[x].any(),"No-op drift")
    overlap={}
    for plan in PLANS[1:]:
        valid=d["whole_valid"]&d[plan+"_valid"]
        split=d["whole_draw"]+2*d[plan+"_draw"]
        overlap[plan]={}
        for j,name in enumerate(("neither","whole_only","other_only","both")):
            k=valid&(split==j)
            delta=d["g18_win"].astype(int)-d["ppo_win"]
            overlap[plan][name]=dict(n=int(k.sum()),gold_net=int(delta[k].sum()),requests=int((k&(d["route"]>0)).sum()))
    main=values["primary"]["all"]
    conditions=dict(interval=main["win"]["ci"][0]>0.,no_flag_increase=main["alert"]["net"]<=0,
        positive_domains=all(values["primary"][k]["win"]["net"]>0 for k in ("fixed","noise")))
    return dict(comparisons=values,phase=phase,overlap=overlap,conditions=conditions,review=all(conditions.values()))


def csvbytes(d):
    output=StringIO(newline="")
    writer=csv.writer(output)
    writer.writerow(list(d))
    for i in range(len(d["board"])):
        writer.writerow([float(v[i]) if v.dtype.kind=="f" else int(v[i]) for v in d.values()])
    return output.getvalue().encode("utf-8-sig")


def dry():
    parts=[]
    for tag in SEEDS:
        a=old(tag)
        parts.append(regular(tag,gold(tag,a,a)))
    d=join(parts)
    z=summary(d)["comparisons"]
    check(z["primary"]["all"]["win"]["net"]==0,"Fake primary gain")
    expected=read(SRC/"report.json")
    for k,name in (("secondary","mean_gate"),("exploratory","fused")):
        x=z[k]["all"]
        actual=expected["stats"][name]
        check(x["n"]==actual["n"] and x["win"]["net"]==actual["effects"][name+"_whole_win"]["net"],"Old score")
    print("Existing PPO as both gold arms. No new score.",{k:z[k]["all"] for k in ("primary","secondary","exploratory")})
    return d


def evaluate(protocol):
    check(read(OUT/"engine.json")==read(LOCK)["engine"],"Engine drift")
    proof={}
    parts=[]
    for tag in SEEDS:
        d,proof[tag]=trajectory(tag,protocol)
        parts.append(regular(tag,d))
        print(tag,"verified original PPO, both complete trajectories and regular draws",flush=True)
    data=join(parts)
    res=summary(data)
    put(OUT/"pairs.csv",csvbytes(data))
    res.update(protocol=protocol,proof=proof,engine=sha(OUT/"engine.json"),csv=sha(OUT/"pairs.csv"))
    put(OUT/"report.json",res)
    from strategy_v2.fuse294_gold_report import publish
    publish(res)
    for k in ("primary","secondary","exploratory"):
        print(k,res["comparisons"][k]["all"])
