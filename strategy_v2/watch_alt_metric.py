"""Paired status errors and action choices. Board resampling reuses watch_metric.estimate."""
import numpy as np
from strategy_v2.watch_metric import estimate,auc


def summarize(p,y):
    lead=y==2
    behind=y==0
    status=p.argmax(-1)
    return dict(accuracy=float((status==y).mean()),lead_auc=auc(p[:,2],lead),behind_auc=auc(p[:,0],behind),
                brier=float(((p-np.eye(3)[y])**2).sum(-1).mean()),
                lead_brier=float(((p[:,2]-lead)**2).mean()),behind_brier=float(((p[:,0]-behind)**2).mean()),
                confusion=np.bincount(3*y+status,minlength=9).reshape(3,3).tolist())


def actions(a,y):
    g=np.asarray(a,bool)
    return dict(n=len(y),attempt=int(g.sum()),held=int((~g).sum()),
                released_status=np.bincount(y[g],minlength=3).tolist(),
                held_status=np.bincount(y[~g],minlength=3).tolist(),
                ahead_rate_if_sent=float((y[g]==2).mean()) if g.any() else None,
                missed_ahead_fraction=float(g[y==2].mean()) if (y==2).any() else None,
                retained_behind_fraction=float(g[y==0].mean()) if (y==0).any() else None)


def diagnostics(d,mask,hist,linear,action):
    if not mask.any(): return dict(n=0)
    y=d["status"][mask,-1]
    ahead=y==2
    behind=y==0
    old=d["x"][mask,-1]
    forecasts=dict(hist=hist[mask],linear=linear[mask],mean=(hist[mask]+linear[mask])*.5)
    if "p_status" in d: forecasts["gru"]=d["p_status"][mask]
    metrics={name:summarize(p,y) for name,p in forecasts.items()}
    metrics["flow"]=dict(lead_auc=auc(old[:,12],ahead),
                         lead_brier=float(((old[:,12]-ahead)**2).mean()),
                         behind_brier=float(((old[:,13]-behind)**2).mean()))
    err=(forecasts["mean"][:,2]-ahead)**2
    cols=dict(count=mask,total=mask)
    for name,v in dict(flow=old[:,12],**{k:p[:,2] for k,p in forecasts.items() if k!="mean"}).items():
        col=np.zeros(len(mask))
        col[mask]=err-(v-ahead)**2
        cols["mean_minus_"+name]=col
    result=dict(n=len(y),boards=len(np.unique(d["board"][mask])),
                labels=np.bincount(y,minlength=3).tolist(),forecasts=metrics,
                paired_lead_brier_x100=estimate(d["board"],cols))
    if d["eligible"][mask].all():
        result["probes"]={"prior":actions(d["eligible"][mask],y),"stat":actions(action[mask],y)}
        if "veto" in d:
            result["probes"]["gru"]=actions(d["veto"][mask],y)
            result["stat_gru_disagree"]=int((d["veto"][mask]!=action[mask]).sum())
    return result
