"""Clustered win and alert statistics for the fixed list of prior-frozen policies."""
import numpy as np
from strategy_v2.whole294_metrics import compare,paired
from strategy_v2.watch_metric import auc,categorical
MAIN=("both","both_guard","safe_net")

def simultaneous(board,mask,flip):
    n=np.stack((mask,flip),1).astype(float)
    draw=0
    rng=np.random.default_rng(108153)
    for group in np.unique(board//10000):
        use=board//10000==group
        labels,ix=np.unique(board[use],return_inverse=True)
        tot=np.zeros((len(labels),2))
        np.add.at(tot,ix,n[use])
        m=len(labels);r=rng.integers(m,size=(16384,m))
        cnt=np.zeros((len(r),m))
        np.add.at(cnt,(np.arange(len(r))[:,None],r),1)
        draw+=cnt@tot
    return np.percentile(100.*draw[:,1]/np.maximum(draw[:,0],1),[.83,99.17]).tolist()

def study(d,z,wide=False):
    row=np.arange(len(d["side"]))
    ext=d["role"]<8
    view=lambda k,p:d[k][row,z[p]]
    out={}
    for k in MAIN:
        info=paired(d,z,ext,k,"whole")
        ef=info["effects"]
        mask=ext&view("valid",k)&view("valid","whole")
        flip=(view("win",k).astype(int)-view("win","whole"))*mask
        info["simultaneous"]=simultaneous(d["board"],mask,flip)
        info["criteria"]=bool(info["simultaneous"][0]>0 and ef[k+"_whole_alert"]["net"]<=0 and ef[k+"_whole_match_alert"]["net"]<=0)
        info["changed_105"]=int((mask&(z[k]//3!=z["whole"]//3)).sum())
        info["only_111"]=int((mask&(z[k]//3==z["whole"]//3)&(z[k]!=z["whole"])).sum())
        info["scores"]={p:view("score",p)[mask].sum(0).tolist() for p in (k,"whole")}
        diff=z[k]!=z["whole"]
        def missing(b):
            def w(t,i):return np.where(view("valid",t),view("win",t),i).astype(int)
            return int(((w(k,b)-w("whole",1-b))*diff*ext).sum())
        info["bounds"]=[missing(0),missing(1)]
        out[k]=info
    adj=[(k,"whole") for k in z if k!="whole"]
    adj.extend((k,j) for k,j in [("both","both_no_turn"),("both","both_no_score"),("both","both_commit"),("both_guard","both"),
        ("safe_net","no_revision"),("safe_net","old_window"),("safe_net","free_net"),("safe_net","mean_gate"),("free_net","without_response_cost"),
        ("free_net","no_flow"),("safe_net","reply"),("repeat","selective")])
    out["external"]=compare(d,z,ext,adj,True)
    out["siblings"]=compare(d,z,~ext,adj,True)
    if wide:
        out["roles"]={k:[paired(d,z,d["role"]==i,k,"whole") for i in range(12)] for k in MAIN}
        out["sides"]={k:[paired(d,z,ext&(d["side"]==i),k,"whole") for i in (0,1)] for k in MAIN}
    return out

def quality(cache,stage):
    d={k[len(stage)+1:]:v for k,v in cache.items() if k.startswith(stage+"_")}
    ok=d["eligible"]
    def binary(x,y):
        a,b=x[ok],y[ok]
        return dict(auc=auc(a,b),brier=float(((a-b)**2).mean()),rate=float(b.mean()),pred=float(a.mean()))
    def error(x):return float(1000*np.linalg.norm(x[ok]-d["where"][ok],axis=1).mean())
    def cat(y,t):return categorical(y[ok],t[ok])
    result=dict(n=int(ok.sum()),intent=cat(d["intent"],d["before"]),short_intent=cat(d["short_intent"],d["before"]),
         prior_mm=error(d["prior"]),short_mm=error(d["short_prior"]),observed_mm=error(d["observed"]))
    for i,dt in enumerate((1.2,3,6)):
        y=d["pairs"][:,:,i]
        alt=y%5
        orig=y[:,0]//5
        turn=alt!=orig[:,None]
        result[str(dt)]=dict(original=cat(d["natural"][:,i],orig),altered=cat(d["other"][:,:,i],alt),
            changed=binary(d["prob_turn"][:,:,i],turn),short=binary(d["short_turn"][:,:,i],turn))
    for name in ("tree","net"):
        a=d[name+"_flows"][ok]
        b=d["flows"][ok]
        result[name+"_mae"]=abs(a-b).mean((0,1)).tolist()
    result["baseline_mae"]=abs(d["flows"][ok]).mean((0,1)).tolist()
    actions=d["selected"]
    i=np.arange(len(ok));a=np.maximum(0,actions-1)
    moved=ok&(actions>0)
    y=d["pairs"][i,a,1]
    turns=(y%5!=y//5)&moved
    result["active"]=dict(changes=int(moved.sum()),turned=int(turns.sum()),
              direction_was_defend=int(((y//5==1)&turns).sum()),turned_to_defend=int(((y%5==1)&turns).sum()))
    return result
