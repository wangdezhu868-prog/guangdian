"""Matched, stratified by board. All calculations are after simulation has finished."""
import numpy as np

def estimate(boards,cols,eligible=None):
    # Cache multiplicities, not a [sample, board, statistic] cube.
    rows=np.stack(list(cols.values()),1).astype(float)
    total=rows.sum(0)
    rng=np.random.default_rng(108153)
    rep=0
    for group in np.unique(boards//10000):
        use=boards//10000==group
        _,ind=np.unique(boards[use],return_inverse=True)
        n=ind.max()+1
        sums=np.zeros((n,rows.shape[1]))
        np.add.at(sums,ind,rows[use])
        choices=rng.integers(n,size=(16384,n))
        counts=np.zeros((len(choices),n))
        np.add.at(counts,(np.arange(len(choices))[:,None],choices),1)
        rep+=counts@sums
    def one(j):
        idx=1 if list(cols)[j].startswith("worst_") else 0
        unit=100
        return dict(net=float(total[j]),pp=float(unit*total[j]/max(1,total[idx])),
                    ci=np.percentile(unit*rep[:,j]/np.maximum(rep[:,idx],1),[2.5,97.5]).tolist())
    return {k:one(i) for i,k in enumerate(cols) if i>=2}

def stats(d,scope,fifth=False):
    # Positive win ignores unresolved mass tiebreaks, shared conditional gold outcome per row.
    valid=d["valid"]
    mask=scope&valid[:,:5 if fifth else 4].all(1)
    info=dict(total=int(scope.sum()),n=int(mask.sum()))
    if not mask.any():return info
    index=np.arange(len(mask))
    choices=dict(read=0,probe=d["eligible"].astype(int),direct=2*d["eligible"].astype(int),
                 veto=d["veto"],swing=d["swing"],repeat=3)
    if fifth:choices["replan"]=4
    win=d["win"]
    reg=d["outcome"]==2
    gold=d["outcome"]==1
    alert=d["alerts"]
    risk=(d["risk"]>0).any(-1)
    score=d["score"][:,:,0]-d["score"][:,:,1]
    observed=dict(win=win,reg=reg,draw=gold,alert=alert,risk=risk,score=score)
    info["plans"]={}
    diffs=dict(count=mask,total=scope)
    for name,plan in choices.items():
        record={k:int(x[index,plan][mask].sum()) for k,x in observed.items()}
        record.update(requested=int((d["action"][index,plan][mask]>0).sum()),
                pressed=int((d["option"][index,plan][mask]>0).sum()))
        info["plans"][name]=record
    for a,b in [("veto","probe"),("veto","avg"),("probe","avg"),("direct","avg"),("swing","avg"),("swing","veto"),("repeat","read")]+(
            [("replan","avg"),("replan","swing")] if fifth else []):
        for k,x in observed.items():
            if k=="score":continue
            value=x.astype(float)
            left=value[index,choices[a]]
            right=(value[:,0]+value[:,3])*.5 if b=="avg" else value[index,choices[b]]
            diffs[a+"_"+b+"_"+k]=(left-right)*mask
    # Worst-case sensitivity to failed branches; identical choices have identical potential outcome.
    alt=choices["veto"];old=choices["probe"]
    def bound(p,largest):
        return np.where(valid[index,p],win[index,p],largest).astype(float)
    for name,b in [("lower",0),("upper",1)]:
        diffs["worst_"+name]=(bound(alt,b)-bound(old,1-b))*(alt!=old)*scope
    info["effect"]=estimate(d["board"],diffs)
    info["counterfactual_direction_change"]={}
    for i,name in enumerate(("read","probe","direct","repeat")):
        info["counterfactual_direction_change"][name]=(d["direction"][mask,i]!=d["direction"][mask,0]).sum(0).tolist()
    info["trigger_truth"]=[]
    for j in range(3):
        keep=mask&(d["status"][:,-1]==j)
        item=dict(n=int(keep.sum()),veto_held=int(((alt==0)&(old==1)&keep).sum()))
        for name,p in choices.items():item[name]=int(win[index,p][keep].sum())
        info["trigger_truth"].append(item)
    return info

def auc(score,actual):
    score=np.asarray(score).reshape(-1)
    y=np.asarray(actual).reshape(-1).astype(bool)
    n=int(y.sum())
    if n==0 or n==len(y):return None
    _,groups,count=np.unique(score,return_inverse=True,return_counts=True)
    ranks=(count.cumsum()-(count-1)/2.)[groups]
    return float((ranks[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))

def categorical(p,y):
    assert p.shape[:-1]==y.shape
    return dict(n=int(y.size),acc=float((p.argmax(-1)==y).mean()),
                brier=float(((p-np.eye(p.shape[-1])[y])**2).sum(-1).mean()))
def predict_summary(d,z,mask):
    out={}
    y=d["status"][mask,-1]
    true_lead=(y==2)
    true_behind=(y==0)
    ycmd=d["direction"][mask,:3]
    for name,(p,b,m,t,r) in z.items():
        turn=ycmd[:,1:]!=ycmd[:,:1]
        summary=categorical(p[mask],y)
        summary.update(lead_auc=auc(p[mask,2],true_lead),behind_auc=auc(p[mask,0],true_behind),
            behind_brier=float(np.mean((p[mask,0]-true_behind)**2)),
            lead_brier=float(np.mean((p[mask,2]-true_lead)**2)),
            terminal=categorical(b[mask],d["outcome"][mask,:3]),
            alert_brier=float(np.mean((r[mask]-d["alerts"][mask,:3])**2)),horizons=[])
        for i in range(3):
            q=t[mask,:,i];actual=turn[:,:,i]
            summary["horizons"].append(dict(
                natural=categorical(m[mask,0,i],ycmd[:,0,i]),alternative=categorical(m[mask,1:,i],ycmd[:,1:,i]),
                turn_auc=auc(q,actual),turn_brier=float(np.mean((q-actual)**2)),rate=float(actual.mean())))
        out[name]=summary
    lead,behind=d["x"][mask,-1,12:14].T
    out["flow"]=dict(lead_brier=float(np.mean((lead-true_lead)**2)),behind_brier=float(np.mean((behind-true_behind)**2)),
                   lead_auc=auc(lead,true_lead),behind_auc=auc(behind,true_behind))
    return out
