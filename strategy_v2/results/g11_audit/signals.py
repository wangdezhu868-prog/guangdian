"""Post-hoc gate checks. Input to each guard stops before the t=20 command."""
import sys
sys.dont_write_bytecode=True
from recheck import archive,MODES,np,digest,Path,save,dump,checked
from strategy_v2.g11_policy import pick
from strategy_v2.g11_data import readings


def guard_set(mode,hist,plates,state,z):
    # All arrays passed into this function contain a single causal window, ending at t=20.
    x=hist[:,-1]
    eta=state[:,:3]
    velocity_gap=np.linalg.norm(hist[:,:,40:42]-150.*hist[:,:,42:44],axis=-1).mean(1)
    prior=z["last_features"]
    p=prior[:,1:4].sum(1)
    # Values use millimetres, seconds, and physical field coordinates.
    guards=dict(depth_ge1800=x[:,0]>=1800,offset_ge450=x[:,1]>=450,away_ge250=x[:,2]<=-250,
         lateral_ge60=x[:,3]>=60,own_strip=x[:,5]>0,other_strip=x[:,7]>0,own_near=x[:,4]>0,
         nearest_dx_ge250=x[:,8]>=250,nearest_dy_ge250=x[:,9]>=250,own_frame_old=x[:,10]>=.3,
         rival_behind_ge500=x[:,12]>=500,rival_lateral_ge900=x[:,13]>=900,
         rival_away_fast=x[:,14]<=-400,abs_rival_vy_ge150=abs(x[:,22])>=150,rival_frame_old=x[:,23]>=.3,
         active_return=x[:,16]>.5,own_gap_ge100=x[:,28]>=100,other_gap_ge100=x[:,33]>=100,
         near_disks_ge3=x[:,38]>=3,other_edge=x[:,34]>0,own_edge=x[:,32]>0,
         tracking_error_ge90=velocity_gap>=90,eta_ge3p3=eta.min(1)>=3.3,adv_ge0p12=z["adv"]>=.12,
         p_own_ge0p05=z["contact"][:,0]>=.05,p_rival_new_ge0p5=p>=.5,
         p_rival_same_y=((prior[:,-1]>=.5)==(x[:,20]>=0)))
    if mode=="fused":
        guards.update(pressure_now=plates[:,-1].any(1),pressure_recent=plates.any((1,2)))
    return guards


def rules(mode,d,z):
    b=readings(d)[:,0] if mode=="fused" else None
    guards=guard_set(mode,d["hist"][:,0],b,d["st"][:,0],
                      {k:z[k][:,0] for k in ("adv","contact","last_features")})
    early,late=pick(z["adv"],z["legal"],z["held"]).T
    checked(np.array_equal(np.where(early,2,np.where(late,3,0)),z["action"]),"Baseline mismatch")
    actions=dict(ppo=np.zeros(len(d["board"]),int),unchanged=z["action"])
    # Denied early switches may still use the unmodified late decision on the PPO history.
    for name,f in guards.items():
        for label,keep in (("yes",f),("no",~f)):
            actions[name+"_"+label]=np.where(early&keep,2,np.where(late,3,0))
    return actions,guards


def summarize(d,a,r):
    n=len(a)
    i=np.arange(n)
    y=d["win"][i,a]
    flag=d["risk"][i,a]
    delta=y-d["win"][:,0]
    replacement=np.where(a>0,1,0)
    delta2=y-d["win"][i,replacement]
    return dict(early=(a==2).sum(),late=(a==3).sum(),boards_switched=len(set(d["board"][a!=0])),
         wins=y.sum(),risk=flag.sum(),delta=delta.sum(),main=delta[d["domain"]==0].sum(),
         random=delta[d["domain"]==1].sum(),vs_repeat=delta2.sum(),vs_unchanged=(y-r).sum())


def board_gains(y,idx):
    result=np.zeros((idx.max()+1,y.shape[1]))
    np.add.at(result,idx,y)
    return result


def bootstrap(d,matrix):
    # Max absolute centered deviation, in all-start percentage points.
    # Equal-sized clusters. Resample 48 layouts within each physics regime.
    keys,idx=np.unique(d["board"],return_inverse=True)
    domains=np.array([d["domain"][idx==j][0] for j in range(len(keys))])
    checked(np.all(np.bincount(idx)==10),"Opponent and side grouping")
    board=board_gains(matrix,idx)
    rng=np.random.default_rng(81043)
    draws=np.zeros((8192,len(keys)))
    for t in (0,1):
        ids=np.flatnonzero(domains==t)
        draws[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=len(draws))
    totals=draws@board
    spread=100.*np.max(abs(totals-board.sum(0)),axis=1)/len(idx)
    return np.percentile(100.*totals/len(idx),[2.5,97.5],axis=0).T,np.percentile(spread,95.)


def choose(d,arms,train):
    # Same one-board-standard-error penalty as g8_fit.grouped_score.
    # Compare actual selected outcomes against the average PPO reference on the same requests.
    i=np.arange(len(train))
    value=d["win"]-.10*d["risk"]
    delta=value[i[:,None],arms]-np.where(arms>0,value[:,:2].mean(1)[:,None],value[:,0,None])
    ids,idx=np.unique(d["board"][train],return_inverse=True)
    g=board_gains(delta[train],idx)
    merit=g.sum(0)-np.sqrt(len(ids))*g.std(axis=0,ddof=1)
    return int(merit.argmax())


def crossfit(mode,d,actions,ref):
    ys=d["board"]
    keys=list(actions)
    arms=np.column_stack(list(actions.values()))
    reports={}
    for name,fold in [("mod8",ys%8),("physical_transfer",d["domain"])]:
        result=np.full(len(ys),-1,int)
        choices=[]
        for b in np.unique(fold):
            test=fold==b
            checked(set(ys[test]).isdisjoint(ys[~test]),"Fold overlap")
            chosen=choose(d,arms,~test)
            result[test]=arms[test,chosen]
            gain=d["win"][np.flatnonzero(test),result[test]]-d["win"][test,0]
            choices.append(dict(fold=b,winner=keys[chosen],held_out_gain=gain.sum(),
                                 held_out_requests=(result[test]>0).sum()))
        checked(np.all(result>=0),"Missing test action")
        reports[name]=dict(choices=choices,totals=summarize(d,result,ref))
    return reports


def detail(mode,d,z,g,r):
    # Across requested early interventions only, label failures with a late win in the PPO branch.
    i=np.arange(len(d["board"]))
    a=z["action"]
    pre=d["win"][:,0]
    post=d["win"][i,a]
    gain=post>pre
    loss=post<pre
    late_gain=gain&(r["gold_time"][a,i]>8)
    late_loss=loss&(r["gold_time"][0]>8)
    rows=[]
    for name,bits in g.items():
        for value in (0,1):
            k=(a==2)&(bits==value)
            if not k.any():
                continue
            rows.append(dict(mode=mode,feature=name,flag=value,n=k.sum(),layouts=len(set(d["board"][k])),
                        gain=gain[k].sum(),loss=loss[k].sum(),net=(post-pre)[k].sum(),
                        main=(post-pre)[k&(d["domain"]==0)].sum(),random=(post-pre)[k&(d["domain"]==1)].sum(),
                        late_gain=late_gain[k].sum(),late_loss=late_loss[k].sum()))
    return rows


def main():
    d,m,r,source=archive()
    source["gate_script"]=digest(Path(__file__))
    y=d["win"]
    i=np.arange(len(y))
    rows=[]
    times=[]
    contrasts=[]
    reports={}
    emitted=[]
    for mode in MODES:
        z=m[mode]
        actions,guards=rules(mode,d,z)
        times+=detail(mode,d,z,guards,r)
        initial=y[i,z["action"]]
        reports[mode]=crossfit(mode,d,actions,initial)
        for name,a in actions.items():
            stats=summarize(d,a,initial)
            contrasts.extend([y[i,a]-y[:,0],y[i,a]-initial])
            rows.append(dict(mode=mode,rule=name,**stats))
        # Keep the full matrix of observed signals; simulator labels are excluded.
        for j in np.flatnonzero(z["action"]==2):
            emitted.append(dict(mode=mode,row=j,board=d["board"][j],side=d["side"][j],
                    **{k:int(v[j]) for k,v in guards.items()}))
    ci,band=bootstrap(d,np.column_stack(contrasts))
    for j,row in enumerate(rows):
        for k,delta in enumerate(("delta","vs_unchanged")):
            avg=100.*row[delta]/len(y)
            row[delta+"_pp"]=round(avg,3)
            row[delta+"_lo"]=round(ci[2*j+k,0],3)
            row[delta+"_hi"]=round(ci[2*j+k,1],3)
            row[delta+"_simultaneous_lo"]=round(avg-band,3)
            row[delta+"_simultaneous_hi"]=round(avg+band,3)
    dump("rules.csv",rows)
    dump("subsets.csv",times)
    dump("pre3s.csv",emitted)
    save("gates.json",dict(source=source,family_size=len(contrasts),max_band_pp=band,crossfit=reports,
            best_naive={mode:max((s for s in rows if s["mode"]==mode),key=lambda z:z["wins"]) for mode in MODES}))
    print("Static contrasts",len(contrasts),"simultaneous absolute band",band)
    for mode in MODES:
        print(mode,reports[mode]["mod8"]["totals"],reports[mode]["physical_transfer"]["totals"])
        print([r["winner"] for r in reports[mode]["mod8"]["choices"]])
        for row in sorted((s for s in rows if s["mode"]==mode),key=lambda r:-r["wins"])[:5]:
            print(row["rule"],[row[k] for k in ("wins","risk","delta","main","random","vs_repeat","delta_lo","delta_hi","delta_simultaneous_lo")])


if __name__=="__main__":
    main()
