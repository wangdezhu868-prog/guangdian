"""Matched analysis. A board, including both sides and all opponents, is the sampling cluster."""
import numpy as np
from strategy_v2.whole294_metrics import compare,paired
from strategy_v2.watch_metric import estimate,categorical,auc
def assess(d,z,wide=False):
    ext=d["role"]<8
    tag=("reply","whole")
    allpairs=[(k,"whole") for k in z if k!="whole"]+[("reply",k) for k in ("commit","network","direct","blind","selective","mid_reply","late_reply")]+[("network","blind"),("network","direct"),("network","greedy_net"),("repeat","selective")]
    out={k:paired(d,z,mask,*tag) for k,mask in (("primary",ext),("family",~ext))}
    out["complete"]=compare(d,z,ext,allpairs,True)
    out["commit"]=paired(d,z,ext,"reply","commit")
    out["memory"]=paired(d,z,ext,"network","blind")
    out["influence"]=paired(d,z,ext,"network","direct")
    out["opening"]=paired(d,z,ext,"reply","selective")
    if wide:
        from strategy_v2.reply294_trial import read,LOCK
        out["by_role"]={name:paired(d,z,d["role"]==i,*tag) for i,name in enumerate(read(LOCK)["roles"])}
        for k in ("side","first"):
            out["by_"+k]=[paired(d,z,ext&(d[k]==j),*tag) for j in range(2 if k=="side" else 3)]
        out["siblings"]=compare(d,z,~ext,allpairs,True)
        u=out["primary"]["effects"]
        out["passed"]=bool(u["reply_whole_win"]["ci"][0]>0 and u["reply_whole_alert"]["net"]<=0)
    r=np.arange(len(ext))
    def endpoint(k,bad):
        return np.where(d["valid"][r,z[k]],d["win"][r,z[k]],bad).astype(int)
    diff=(z["reply"]!=z["whole"])&ext
    out["missing"]=estimate(d["board"],dict(total=ext,count=ext,
        worst_0=diff*(endpoint("reply",0)-endpoint("whole",1)),
        worst_1=diff*(endpoint("reply",1)-endpoint("whole",0))))
    edit=(z["reply"]%3!=z["commit"]%3)
    assert np.array_equal(z["reply"]//3,z["commit"]//3)
    changed=edit&ext&d["valid"][r,z["reply"]]&d["valid"][r,z["commit"]]
    out["correction"]=dict(n=int(changed.sum()),risky=int((changed&~d["fresh"]).sum()),
        from_plan=np.bincount((z["commit"]%3*3+z["reply"]%3)[changed],minlength=9).reshape(3,3).tolist())
    return out
def quality(data,k):
    z={a[len(k)+1:]:v for a,v in data.items() if a.startswith(k+"_")}
    mask=z["eligible"]
    def brier(p,y):
        a=p[mask];b=y[mask]
        return dict(auc=auc(a,b),brier=float(((a-b)**2).mean()),actual=float(b.mean()),pred=float(a.mean()))
    def error(x,y):return float(np.linalg.norm(x[mask]-y[mask],axis=-1).mean()*1000.)
    def klass(x,y):return categorical(x[mask],y[mask])
    rec=dict(n=int(mask.sum()),prior=klass(z["previous"],z["prev"]),position_prior=error(z["prior"][:,:2],z["xy"]),
       position_persistence=error(z["prior_at"],z["xy"]),velocity_prior=float(np.linalg.norm(z["prior"][mask,2:]-z["vel"][mask],axis=-1).mean()),
       observed=error(z["now_at"],z["xy"]))
    for idx,sec in enumerate((1.2,3,6)):
        a=z["pair"][:,:,idx];label=np.column_stack((a[:,0]//5,a%5))
        ab=z["joint"][:,:,idx].reshape(-1,2,5,5)
        alt=ab.sum(-2)
        natural=z["original"][:,idx]
        shift=label[:,1:]!=label[:,:1]
        y=dict(natural=klass(natural,label[:,0]),alternate=klass(alt,label[:,1:]),all=klass(np.concatenate([natural[:,None],alt],axis=1),label),
            turn=brier(z["turn"][:,:,idx],shift))
        if idx:
            j=idx-1
            y.update(movement=error(z["movement"][:,:,j],z["loc"][:,:,j]),
                trust_stop=error(z["now_at"][:,None],z["loc"][:,:,j]),
                toward=klass(z["effect"][:,:,j],z["signs"][:,:,j]),
                displaced=brier(z["displaced"][:,:,j],z["moved"][:,:,j]))
            selected=(mask[:,None]&(z["chosen"][:,None]==np.arange(1,3)))
            moves=z["signs"][:,:,j]
            y["selected"]=dict(n=int(selected.sum()),turn=int(shift[selected].sum()),
               moved=int(z["moved"][:,:,j][selected].sum()),toward=int(((moves==2)&selected).sum()),
               away=int(((moves==0)&selected).sum()),no_displacement=int((shift&selected&~z["moved"][:,:,j]).sum()))
            if j==0:
                tree=z["tree"]
                y.update(tree_direction=klass(tree[:,9:24].reshape(-1,3,5),label),tree_turn=brier(tree[:,24:26],shift),
                    tree_displaced=brier(tree[:,26:28],z["moved"][:,:,0]),tree_pressure=klass(tree[:,28:34].reshape(-1,2,3),moves))
                # Previous neural model on *this* parent; no comparison across mismatched chosen states.
                y.update(last_direction=klass(z["old_direction"],label),last_turn=brier(z["old_turn"],shift),last_displaced=brier(z["old_far"],z["moved"][:,:,0]))
        rec[str(sec)]=y
    return rec
