"""CPU verification of the two fresh gold executions and paired whole/safe_net endgames."""
from io import StringIO
from functools import lru_cache
from pathlib import Path
import csv
import numpy as np
from strategy_v2.stable294_gold import ROOT,SRC,OUT,SETS,ROLES,KEYS,ARMS,N,BOOT,SEED,LOCK,check,put,load,digest,prior
from strategy_v2.g15_live import Camera
from strategy_v2.g10_inputs import vision,encode


def scored(loc,color,value):
    x,y=loc[...,0],loc[...,1]
    live=(y>.7335)&(y<1.2665)
    return np.stack([(live&mask& (color==team))*value for team,mask in
                     ((1,(x>.0335)&(x<.3665)),(2,(x>2.6335)&(x<2.9665)))],-2).sum(-1)


def compare_bits(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return False
    return np.array_equal(np.ascontiguousarray(a).view(np.uint8),np.ascontiguousarray(b).view(np.uint8))


def predictions(z):
    # Reconstruct both query windows from recorded observations. No calls to simulator.
    cam=Camera(ROOT/"results")
    side=z["side"]
    active=z["active"]
    route=np.zeros(len(side),int)
    scores=np.zeros((len(side),2),np.float32)
    for j,t in enumerate((20,24)):
        local=z["local"][:,4*j:4*j+6]
        tr=z["tracks"][:,4*j:4*j+6]
        v=[vision(local[:,k],tr[:,k],side) for k in range(6)]
        x=np.stack([encode(t-5+k,v[k-1],v[k],tr[:,k],side,z["cmd"][:,t-6+k,0]) for k in range(1,6)],1)
        f,take,skill=cam.features(t,x,tr[:,-1],z["state"][:,j],side,active[:,t])
        take&=route==0
        scores[:,j]=f[:,-1]
        check(np.array_equal(skill[take],z["skill"][take,t,0]),"Requested change not executed")
        route[take]=t
    check(np.array_equal(route,z["route"]) and np.allclose(scores,z["estimate"],atol=1.e-7,rtol=0.),"G17 re-evaluation")
    return route


def validate(tag,arm,z):
    i=np.arange(N)
    seed,dr,n=SETS[tag]
    side=z["side"]
    check(np.array_equal(z["role"],i//192) and np.array_equal(side,i%2),"Pair assignment")
    check(np.array_equal(z["board"],seed+800000+(i//2)%n),"Gold seeds")
    check(np.array_equal(z["sensors"],np.stack([side,1-side],1)),"Candidate camera, opponent lidar")
    for key in ("q0","colors","values","params","delay"):
        r=z[key].reshape(8,n,2,-1)
        check((r==r[:1,:,:1]).all(),key+" grouping")
    check(np.isfinite(z["params"]).all() and (np.ptp(z["params"][:,0])>0)==dr,"DR")
    check(z["active"].shape==(N,400) and z["qpos"].shape==(N,400,100) and z["cmd"].shape==(N,400,2,2),"Full telemetry")
    check(z["local"].shape==(N,10,28) and z["tracks"].shape==(N,10,32,6),"Local features")
    check(np.array_equal(z["q0"],z["qpos"][:,0]),"Bad initial layout")
    check(np.array_equal(z["valid"].astype(bool),z["health"]==0),"Health")
    valid=z["valid"].astype(bool)
    time=z["gold_time"]
    flags=z["foul_counts"]
    check(np.all((time>=0.)&(time<=60.0001)) and (flags>=0).all(),"Bad time or warning")
    expected=(time[:,None]==0.)|(time[:,None]>np.arange(400)*.15+.0005)
    check(np.array_equal(expected[valid],z["active"][valid]),"Post-event samples")
    for k in ("qpos","cmd","skill","tracks","local","settled_q"):
        check(np.isfinite(z[k]).all(),"Nonfinite "+k)
    for k in ("qpos","cmd","skill"):
        check((z[k][~z["active"]]==(-1 if k=="skill" else 0)).all(),"Post-event "+k)
    c=z["colors"]
    val=z["values"]
    pts=scored(z["settled_q"][:,4:].reshape(N,32,3),c,val)
    mask=(pts[:,0]>0)+2*(pts[:,1]>0)
    winner=np.where((mask==1)|(mask==2),mask-1,-1)
    for key,val_ in (("gold_mask",mask),("score",pts),("winner",winner)):
        check(np.array_equal(z[key][valid],val_[valid]),"Final "+key)
    check(np.array_equal(mask[valid]>0,time[valid]>0),"First-goal event")
    for left in range(0,N,96):
        ids=np.arange(left,left+96)
        q=z["qpos"][left:left+96,:,4:].reshape(96,400,32,3)
        hit=scored(q,c[ids,None],val[ids,None]).any(2)
        check(not (valid[ids,None]&hit&z["active"][ids]).any(),"Scored before declared first goal")
    if arm=="vision":
        predictions(z)
    else:
        check(not z["route"].any() and not z["estimate"].any(),"PPO contamination")


def archives(tag,protocol):
    old=prior(tag)
    rows=[]
    proof={}
    for arm in ARMS:
        p=OUT/(tag+"_"+arm+".npz")
        m=load(p.with_suffix(".json"))
        check(m["protocol"]==protocol and m["digest"]==digest(p) and m["tag"]==tag and m["arm"]==arm,"Raw source")
        check(m["original"]==digest(SRC/(tag+"_gold.json")),"Changed reference")
        with np.load(p,allow_pickle=False) as file:
            z=dict(file)
        validate(tag,arm,z)
        rows.append(z)
        drift={k:int((z[k]!=old[k]).reshape(N,-1).any(1).sum()) for k in KEYS}
        check(m["changed_from_old"]==drift,"Recorded drift")
        if arm=="ppo":
            check(not any(drift.values()),"Reference PPO mismatch, all rows retained. Inspect "+str(drift))
        proof[arm]=dict(raw=m["digest"],source=digest(p.with_suffix(".json")),fields=drift,
                        seconds=m["seconds"],device=m["device"],valid=m["valid"])
    a,b=rows
    for key in ("board","side","role","colors","values","q0","sensors","params","delay"):
        check(compare_bits(a[key],b[key]),"Reset mismatch "+key)
    # Decision at t is before the issued command at t. The opponent cannot observe it until t+1.
    for stage in (20,24,0):
        use=b["route"]==stage
        stop=stage if stage else 400
        for key in ("active","qpos","cmd","skill","local","tracks","state"):
            count={"active":stop+1,"qpos":stop+1,"local":stop-14,"tracks":stop-14,"state":1 if stop==20 else 2}.get(key,stop)
            # Bounded scratch memory, including for large pass subsets.
            for start in range(0,N,96):
                i=np.flatnonzero(use[start:start+96])+start
                check(compare_bits(a[key][i,:count],b[key][i,:count]),"Divergent prefix "+key+" stage "+str(stage))
        if stage:
            check(np.array_equal(a["cmd"][use,stage,1],b["cmd"][use,stage,1]),"Rival saw a future intervention")
        else:
            for key in (*KEYS,"settled_q","gold_mask"):
                check(compare_bits(a[key][use],b[key][use]),"Different no-op outcome "+key)
    proof["stable_passes"]=int((b["route"]==0).sum())
    proof["br2_aliases"]={arm:{ROLES[k]:int(sum(not np.array_equal(z[key][4*192:5*192],z[key][k*192:(k+1)*192])
        for key in KEYS)) for k in (6,7)} for arm,z in zip(ARMS,rows)}
    return gold_table(tag,a,b),proof


def gold_table(tag,a,b):
    i=np.arange(N)
    side=i%2
    r=dict(role=i//192,side=side,board=SETS[tag][0]+i//2%96,domain=np.full(N,int(tag=="noise")),
           route=b.get("route",np.zeros(N,dtype=int)))
    for arm,z in zip(ARMS,(a,b)):
        key=arm+"_"
        r[key+"winner"]=z["winner"]
        r[key+"valid"]=z["valid"].astype(bool)
        r[key+"time"]=z["gold_time"]
        r[key+"warn"]=z["foul_counts"][i,side].sum(1)
        r[key+"win"]=(z["winner"]==side)&r[key+"valid"]
        r[key+"alert"]=r[key+"warn"]>0
        r[key+"own"]=z["score"][i,side]
        r[key+"rival"]=z["score"][i,1-side]
    return r


def attach(tag,r):
    p=SRC/tag
    result=load(p/"results.json")
    manifest=load(p/"manifest.json")
    check(result["seal"]==digest(SRC/"comparison.json") and manifest["plan"]==digest(SRC/"design.json"),"Regular source")
    check(manifest["roles"][:8]==list(ROLES) and manifest["layouts"]==96 and manifest["dr"]==SETS[tag][1],"Regular schedule")
    check(result["proof"]["gold"]==digest(SRC/(tag+"_gold.json")),"Wrong link to regular")
    check(not any(result["proof"]["replay"].values()),"Regular replay discrepancies")
    check(manifest["sha"]==digest(p/"data.npz")==result["proof"]["sample"],"Regular raw data")
    for k in ("choices","outcomes","output"):
        check(result[k]==digest(p/(k+".npz")),"Regular "+k)
    with np.load(p/"outcomes.npz",allow_pickle=False) as h:
        d={k:h[k][:N] for k in h.files}
    with np.load(p/"choices.npz",allow_pickle=False) as h:
        paths={k:h[k][:N] for k in ("whole","safe_net")}
    with np.load(p/"output.npz",allow_pickle=False) as h:
        check(np.array_equal(paths["safe_net"],3*h["mid_selected"][:N]+h["late_selected"][:N]),"Frozen safe_net")
    for key in ("side","role","board"):
        check(np.array_equal(d[key],r[key]),"Match keys "+key)
    check(np.array_equal(d["gold"],r["ppo_winner"]) and np.array_equal(d["gold_ok"],r["ppo_valid"]),"Original gold")
    check(np.array_equal(d["gold_fouls"].sum(1),r["ppo_warn"]),"Original fouls")
    with np.load(p/"data.npz",allow_pickle=False) as h:
        for k in ("side","role","board","score","regular","risk","points"):
            check(np.array_equal(d[k],h[k][:N]),"Raw "+k)
        check(np.array_equal(d["valid"],h["points"][:N]>=0),"Old valid")
        final=h["final"][:N]
        score=scored(final,h["color"][:N,None],h["value"][:N,None])
        orient=np.where(r["side"][:,None,None]==0,score,score[:,:,::-1])
        check(np.array_equal(orient[d["valid"]],d["score"][d["valid"]]),"Regulation terminal score")
    i=np.arange(N)
    r["all_healthy"]=d["valid"].all(1)
    for name,path in paths.items():
        key=name+"_"
        idx=i,path
        score=d["score"][idx]
        valid=d["valid"][idx]
        reg=score[:,0]>score[:,1]
        draw=score[:,0]==score[:,1]
        warn=d["risk"][idx].sum(1)
        check(np.array_equal(d["sequence"][idx],9*d["first"]+path),"Chosen regular path")
        r.update({key+"path":path,key+"valid":valid,key+"draw":draw&valid,key+"reg":reg&valid,
                  key+"for":score[:,0],key+"against":score[:,1],key+"warn":warn})
        for arm in ARMS:
            actual=key+arm+"_"
            r[actual+"win"]=valid&(reg|(draw&r[arm+"_win"]))
            r[actual+"warn"]=warn+draw*r[arm+"_warn"]
            r[actual+"alert"]=r[actual+"warn"]>0
            if arm=="ppo":
                for field,prior_field in (("win","win"),("warn","match_warnings"),("alert","match_alert")):
                    check(np.array_equal(r[actual+field][valid],d[prior_field][idx][valid]),"Prior full match "+field)
    return dict(result=digest(p/"results.json"),manifest=digest(p/"manifest.json"),raw=manifest["sha"],
                choices=result["choices"],outcomes=result["outcomes"],output=result["output"])


def join(parts):
    return {k:np.concatenate([q[k] for q in parts]) for k in parts[0]}


def weights(r):
    # One row per bootstrap draw. Regions are always sampled independently.
    random=np.random.default_rng(SEED)
    ids=np.unique(r["board"])
    lookup=np.searchsorted(ids,r["board"])
    mult=np.zeros((BOOT,len(ids)),np.float32)
    for domain in np.unique(r["domain"]):
        labels=np.unique(lookup[r["domain"]==domain])
        m=len(labels)
        check(m==96,"Missing board")
        ix=labels[random.integers(0,m,size=(BOOT,m))]
        np.add.at(mult,(np.arange(BOOT)[:,None],ix),1.)
    return lookup,mult


def summarize(r,final):
    d=r["domain"]
    n=len(d)
    all_rows=np.ones(n,bool)
    main={"all":all_rows,"fixed":d==0,"noise":d==1,"red":r["side"]==0,"white":r["side"]==1,
          "six":r["role"]<6,**{name:r["role"]==k for k,name in enumerate(ROLES)}}
    main={k:v for k,v in main.items() if v.any()}
    health=r["ppo_valid"]&r["vision_valid"]
    idx,mult=weights(r)
    cols=[]
    results={}
    def add(name,label,scope,use,left,right):
        out=results.setdefault(name,{})
        ref=r[left+"_win"].astype(int)
        alt=r[right+"_win"].astype(int)
        delta=alt-ref
        alerts=[r[p+"_alert"].astype(int) for p in (left,right)]
        diff=alerts[1]-alerts[0]
        entry=dict(total=int(scope.sum()),n=int(use.sum()),unavailable=int((scope&~use).sum()),
                   wins=[int(q[use].sum()) for q in (ref,alt)],delta=int(delta[use].sum()),
                   plus=int((use&(delta>0)).sum()),minus=int((use&(delta<0)).sum()),
                   alert=[int(q[use].sum()) for q in alerts],added=int((use&(diff>0)).sum()),
                   removed=int((use&(diff<0)).sum()),warnings=[int(r[p+"_warn"][use].sum()) for p in (left,right)])
        if entry["n"]:
            entry.update(pp=round(100.*entry["delta"]/entry["n"],5),
                         alert_pp=round(100.*diff[use].sum()/entry["n"],5))
        check(entry["plus"]-entry["minus"]==entry["delta"],"Net wins")
        out[label]=entry
        agg=np.zeros((mult.shape[1],3),np.float32)
        np.add.at(agg,idx,np.column_stack((use,use*delta,use*diff)))
        cols.append((entry,agg))
    for group,scope in main.items():
        add("gold",group,scope,scope&health,"ppo","vision")
    info=dict(total=n,eligible_gold=int(health.sum()),groups=results)
    if final:
        joint=r["whole_valid"]&r["safe_net_valid"]
        same=(r["whole_draw"]&r["safe_net_draw"])&joint
        info["both_draws"]=int(same.sum())
        info["both_valid"]=int(joint.sum())
        info["draw_overlap"]={str(k):int((joint&(r["whole_draw"]+2*r["safe_net_draw"]==k)).sum()) for k in range(4)}
        for p in ("whole","safe_net"):
            known=r[p+"_valid"]
            ties=r[p+"_draw"]
            allowed=known&(~ties|health)
            for group,scope in {**main,"common":joint,"all_regular_healthy":r["all_healthy"]}.items():
                left,right=p+"_ppo",p+"_vision"
                add(p,group,scope,scope&allowed,left,right)
                add(p+"_draw",group,scope&ties,scope&ties&health,"ppo","vision")
                a=results[p][group]
                t=results[p+"_draw"][group]
                a["regwins"]=int((scope&r[p+"_reg"]).sum())
                a["draws"]=int((scope&ties).sum())
                a["reginvalid"]=int((scope&~known).sum())
                a["goldinvalid"]=int((scope&ties&~health).sum())
                a["missing_bounds"]=[a["delta"]-a["unavailable"],a["delta"]+a["unavailable"]]
                check([a["regwins"]+v for v in t["wins"]]==a["wins"] and a["delta"]==t["delta"],"Tie decomposition")
            add("shared_draw",p,same,same&health,p+"_ppo",p+"_vision")
        for label,left,right in (("safe_vs_whole","whole_ppo","safe_net_ppo"),
                                 ("safe_vision_vs_whole","whole_ppo","safe_net_vision"),
                                 ("safe_vs_whole_vision","whole_vision","safe_net_vision")):
            use=joint&(~(r["whole_draw"]|r["safe_net_draw"])|health)
            add("cross",label,all_rows,use,left,right)
    info["timing"]={}
    contexts={"gold":health}
    if final:
        contexts.update(whole=health&r["whole_draw"],safe_net=health&r["safe_net_draw"])
    for context,base in contexts.items():
        route={}
        for stage in (0,20,24):
            k=base&(r["route"]==stage)
            delta=r["vision_win"].astype(int)-r["ppo_win"].astype(int)
            route[str(stage)]=dict(n=int(k.sum()),plus=int((k&(delta>0)).sum()),minus=int((k&(delta<0)).sum()),
                                   delta=int(delta[k].sum()))
        check(route["0"]["plus"]==route["0"]["minus"]==0,"Pass-through drift")
        check(sum(q["delta"] for q in route.values())==results[context]["all"]["delta"],"Timing decomposition")
        info["timing"][context]=route
    # Wins and alerts are bounded integers, exact in float32 for this problem size.
    for first in range(0,len(cols),24):
        group=cols[first:first+24]
        draws=(mult@np.column_stack([v for _,v in group])).reshape(BOOT,len(group),3)
        for j,(entry,_) in enumerate(group):
            good=draws[:,j,0]>0
            entry["draws_with_data"]=int(good.sum())
            if not good.any():
                continue
            q=100.*draws[good,j,1:].astype(np.float64)/draws[good,j,:1]
            ci=np.round(np.percentile(q,[2.5,97.5],axis=0),5)
            entry["ci"]=ci[:,0].tolist()
            entry["alert_ci"]=ci[:,1].tolist()
    return info


def csvbytes(r):
    buf=StringIO(newline="")
    fields=["domain","role","side","board","gold_board"]+[k for k in r if k not in ("domain","role","side","board")]
    out=csv.DictWriter(buf,fieldnames=fields)
    out.writeheader()
    for i,b in enumerate(r["board"]):
        row={k:(int(v[i]) if v.dtype.kind=="b" else v[i]) for k,v in r.items()}
        row.update(domain=("fixed","noise")[r["domain"][i]],role=ROLES[r["role"][i]],side=("red","white")[r["side"][i]],
                   gold_board=int(b+800000))
        out.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def dry_run():
    parts=[]
    matched=[]
    for tag in SETS:
        old=prior(tag)
        base=gold_table(tag,old,old)
        parts.append(dict(base))
        if (SRC/tag/"results.json").exists():
            attach(tag,base)
            matched.append(base)
    for final,group in ((False,parts),(True,matched)):
        if not group:
            continue
        r=join(group)
        a=summarize(r,final)
        check(all(row["delta"]==0 for k,g in a["groups"].items() if k!="cross" for row in g.values()),"Fake gain")
        check(len(csvbytes(r).splitlines())==len(r["board"])+1,"Lost rows")
        print("Historical zero test",final,a["groups"]["whole" if final else "gold"]["all"])
        # A changed gold only affects a drawn regulation game. Count unresolved as non-wins.
        if final:
            i=np.flatnonzero(r["whole_draw"]&~r["ppo_win"])[0]
            j=np.flatnonzero(~r["whole_draw"]&~r["ppo_win"]&r["whole_valid"])[0]
            r["route"][[i,j]]=20
            r["vision_win"][[i,j]]=True
            for p in ("whole","safe_net"):
                r[p+"_vision_win"]|=r[p+"_draw"]&r["vision_win"]
            s=summarize(r,True)["groups"]
            check(s["gold"]["all"]["delta"]==2 and s["whole"]["all"]["delta"]==1,"Changed nondraw")
            print("Synthetic two gold flips -> one whole match gain. No synthetic data saved.")


def review(protocol,final):
    proof={}
    regs={}
    parts=[]
    for tag in SETS:
        r,proof[tag]=archives(tag,protocol)
        if final:
            regs[tag]=attach(tag,r)
        parts.append(r)
        print(tag,proof[tag],flush=True)
    scores=join(parts)
    s=summarize(scores,final)
    file=OUT/("pairs.csv" if final else "gold.csv")
    put(file,csvbytes(scores))
    s.update(protocol=protocol,archive=proof,regulation=regs,pairs=digest(file))
    put(OUT/("report.json" if final else "gold.json"),s)
    print("gold",s["groups"]["gold"]["all"])
    if final:
        from strategy_v2.stable294_gold_report import publish
        publish(s)
        for p in ("whole","safe_net"):
            print(p,s["groups"][p]["all"],flush=True)
