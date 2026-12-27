"""Outcome decomposition: protected leads, lost opportunities and the value of a draw."""
import numpy as np
from strategy_v2.watch_report import check,join,OUT,read,save,digest,LOCK
from strategy_v2.watch_metric import estimate
from strategy_v2.watch_collect import RIVALS

def study(d):
    x=d["eligible"]
    ext=d["role"]<len(RIVALS)
    ok=d["valid"][:,:4].all(1)&ext
    gate=ok&x
    hold=gate&(d["veto"]==0)
    regular=(d["outcome"]==2).astype(float)
    draw=(d["outcome"]==1).astype(float)
    win=d["win"].astype(float)
    orig=win[:,0]
    idx=np.arange(len(x))
    delta=(orig-win[:,1])*hold
    def compare(chosen,a,c=.5):
        w=a[:,0]*(1-c)+a[:,3]*c
        return np.where(chosen==0,0.,a[idx,chosen]-w)
    stats=dict(all=ok,total=ext)
    programs={"probe":x.astype(int),"veto":d["veto"],"swing":d["swing"]}
    for k,v in programs.items():
        stats[k+"_same_baseline"]=ok*compare(v,win,0.)
        stats[k+"_vs_replicates"]=ok*compare(v,win)
        stats[k+"_new_alerts"]=ok*compare(v,d["alerts"].astype(float))
    stats["veto_probe"]=delta
    all_est=estimate(d["board"],stats)
    qcols=dict(gate=gate,total=x&ext)
    for name,a in programs.items():
        for q in (0,.25,.5,.75,1):
            qcols[name+"_"+str(q)]=gate*compare(a,regular+draw*q)
    qcols["veto_minus_probe_reg"]=hold*(regular[:,0]-regular[:,1])
    qcols["veto_minus_probe_draw"]=hold*(draw[:,0]-draw[:,1])
    sweep=estimate(d["board"],qcols)
    def group(scope):
        return dict(n=int(scope.sum()),vetoes=int((scope&hold).sum()),protected=int((scope&(delta>0)).sum()),
               missed=int((scope&(delta<0)).sum()),read=int(orig[scope].sum()),probe=int(win[scope,1].sum()),
               veto=int(win[idx,d["veto"]][scope].sum()),model_said_lead=int((scope&(d["p_status"].argmax(1)==2)).sum()))
    shield={k:group(gate&(d["status"][:,-1]==j)) for j,k in enumerate(("trailing","tied","ahead"))}
    strata={key:group(gate&(d["role"]==j)) for j,key in enumerate(RIVALS)}
    awake=ext&d["valid"].all(1)
    switch=awake&(d["second_actions"]>0)
    copies=awake&(d["second_actions"]==0)
    changed=win[:,4]-win[idx,d["swing"]]
    counts={name:dict(n=int(mask.sum()),net=int(changed[mask].sum()),wins=int((changed[mask]>0).sum()),losses=int((changed[mask]<0).sum()))
            for name,mask in (("switched",switch),("continued",copies))}
    return dict(all_rows=all_est,sensitivity=sweep,by_true_lead=shield,by_opponent=strata,second=counts,
                all_triggers=group(gate),uncertain=int(((d["veto"]!=d["swing"])&ok).sum()),
                first_duplicate_diff=int((ok&(win[:,0]!=win[:,3])).sum()))
if __name__=="__main__":
    assert read(OUT/"audit.json")["plan"]==digest(LOCK)
    a,b=[check(k)[0] for k in ("verify","dr")]
    result=study(join(a,b))
    result["audit"]=digest(OUT/"audit.json")
    save(OUT/"cost.json",result)
    print(result["all_triggers"],result["second"])
