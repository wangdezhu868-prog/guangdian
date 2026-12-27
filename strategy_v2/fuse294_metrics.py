"""Clustered win and alert statistics for the fixed list of prior-frozen policies."""
import numpy as np
from strategy_v2.whole294_metrics import compare,paired
from strategy_v2.watch_metric import auc,categorical
MAIN=("mean_gate","fused","local")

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
    adj.extend([("fused","local"),("fused","mean_gate"),("fused","commit"),("fused","fused_only105"),
                 ("fused","fused_only111"),("mean_gate","safe_net"),("repeat","selective")])
    out["external"]=compare(d,z,ext,adj,True)
    out["siblings"]=compare(d,z,~ext,adj,True)
    if wide:
        out["roles"]={k:[paired(d,z,d["role"]==i,k,"whole") for i in range(12)] for k in MAIN}
        out["sides"]={k:[paired(d,z,ext&(d["side"]==i),k,"whole") for i in (0,1)] for k in MAIN}
    return out

def quality(z,stage):
    d={k[len(stage)+1:]:v for k,v in z.items() if k.startswith(stage+"_")}
    ok=d["eligible"]
    def binary(x,y):
        a,b=x[ok],y[ok]
        return dict(auc=auc(a,b),brier=float(((a-b)**2).mean()),rate=float(b.mean()),pred=float(a.mean()),
                    count=int(b.size),positives=int(b.sum()))
    out=dict(eligible=int(ok.sum()))
    for j,h in enumerate(("1.2","3","6")):
        y=d["gate"][:,1:,j]
        s=d["shift"][:,1:,j]
        scores={}
        for name in ("fused","local"):
            p=d[name+"_gate"][:,1:,j]
            scores[name]=dict(enter=binary(p[...,1],y==1),vacate=binary(p[...,2],y==2),
                 original=binary(p[:,0,2:].sum(-1),y[:,0]>=2),reply=binary(p[...,1]+p[...,3],y%2==1),
                 shift=binary(d[name+"_shift"][:,1:,j],s))
        scores["before_calibration"]=binary(d["old_turn"][:,:,j],s)
        out[h]=scores
    return out
