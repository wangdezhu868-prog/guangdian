"""Board-clustered paired wins and contacts, shared across initial and live confirmation."""
import numpy as np
from strategy_v2.g3_report import compare
from strategy_v2.g8_design import SHAPE,RIVALS_,checked


def paired(d,branch,apply,ref=0):
    apply=np.asarray(apply,bool)
    n=len(apply)
    shape=(n//np.prod(SHAPE),*SHAPE)
    keep=d["keep"].reshape(shape).all(-1)
    v=d["keep"]
    checked(keep.sum()*2==v.sum(),"Incomplete pairs retained")
    def arrays(key):
        a=d[key][:,ref]
        b=np.where(apply,d[key][:,branch],a)
        return a,b
    a,b=arrays("win")
    ar,br=arrays("risk")
    alarm=arrays("pending")[1]
    def contrast(metric,y,q,allowed=keep):
        return compare(metric,y.reshape(shape),q.reshape(shape),allowed) if allowed.any() else None
    def stratify(col,names):
        return {k:contrast("pure_win",a,b,keep&(d[col].reshape(shape)[...,0]==j)) for j,k in enumerate(names)}
    return dict(n=int(v.sum()),requests=int((apply&v).sum()),wins=int(b[v].sum()),losses=int((1.-b-alarm)[v].sum()),
        pending=int(alarm[v].sum()),win_pct=round(float(100*b[v].mean()),4),risk=int(br[v].sum()),
        selected_before_after=[int(y[apply&v].sum()) for y in (a,b)],primary=contrast("pure_win",a,b),
        risky=contrast("risk",ar,br),domains=stratify("domain",["main","dr"]),rivals=stratify("opponent",RIVALS_))


def compare_all(d,want,branch,repeat,gain):
    allrows=np.ones(len(want),bool)
    r=dict(ppo=paired(d,0,~allrows),replay=paired(d,repeat,allrows),
           selected=paired(d,branch,want),full=paired(d,branch,allrows),
           reference_replay=paired(d,branch,want,ref=repeat),replay_if_requested=paired(d,repeat,want))
    selected=want&d["keep"]
    r["expected_gain"]=round(float(gain[selected].sum()),4)
    for key in ("ppo","replay","selected","full","reference_replay"):
        s=r[key]
        print(key,s["wins"],s["risk"],s["primary"])
    return r
