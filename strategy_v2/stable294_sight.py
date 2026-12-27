"""Do not pass true board scores to controllers. This audit evaluates the information available locally."""
from pathlib import Path
import numpy as np
from strategy_v2.stable294_data import OUT,ROOT,history,digest,read,save,join
from strategy_v2.both294_data import in_goal

def observe(d,late,path):
    r=np.arange(len(path));ix=3*(path//3) if late else np.zeros_like(path)
    prefix="" if late else "mid_"
    u,ok=history(d,late)
    keep=3*r+ix//3 if late else r
    x=u["x"][keep,-1];p=u["p"][keep]
    score=d[prefix+"info"][r,ix,2:4]
    inside=in_goal(d[prefix+"position"][r,ix],d["color"])
    own=d["color"]==d["side"][:,None]+1
    actual=np.stack([((inside&tc)*d["value"]).sum(1) for tc in (own,~own)],1)
    assert np.array_equal(score,actual)
    valid=(p[:,:,13]>.5)
    tracked=np.stack([((valid&believed)*p[:,:,5]*10.).sum(1) for believed in (
           (p[:,:,4]>.5)&(p[:,:,11]>.5),(p[:,:,4]<-.5)&(p[:,:,12]>.5))],1)
    est=x[:,10:12]*20
    home=(x[:,0]*3000<480)&(abs(x[:,1])<=.26)
    ready=ok[keep]&(d["role"]<8)
    return dict(home=home,ok=ready,tracked=tracked,actual=actual,flow=est)
def collect(tag):
    root=OUT/tag
    assert digest(root/"data.npz")==read(root/"manifest.json")["sha"]
    keys=["first_act","side","role","mid_act","tape","color","value"]
    keys+=[k+p for k in ("mid_","") for p in ("ready","stage","tracks","x","position","info")]
    with np.load(root/"data.npz") as f:d={k:f[k] for k in keys}
    with np.load(root/"choices.npz") as f:path=f["whole"]
    out={}
    for k in (0,1):
        a=observe(d,bool(k),path)
        out.update({("late_" if k else "mid_")+j:v for j,v in a.items()})
    np.savez_compressed(root/"sight.npz",**out)
def verify(d):
    result={}
    for k in ("mid_","late_"):
        t={f[len(k):]:v for f,v in d.items() if f.startswith(k)}
        actual=t["actual"][:,1]
        for where,flag in (("home",t["home"]),("other",~t["home"])):
            m=t["ok"]&flag
            pos=m&(actual>=4)
            r=dict(n=int(m.sum()),true=int(pos.sum()))
            for method in ("tracked","flow"):
                pred=t[method][:,1]
                hit=m&(pred>3.5)
                r[method]=dict(calls=int(hit.sum()),tp=int((pos&hit).sum()),miss=int((pos&~hit).sum()),
                    fp=int((hit&~pos).sum()),mae=float(abs(pred[m]-actual[m]).mean()),
                    bias=float((pred[m]-actual[m]).mean()))
            result[k+where]=r
    return result
def run(check):
    groups=[];source={}
    for tag in ("fixed","noise"):
        if not check:collect(tag)
        path=OUT/tag/"sight.npz"
        with np.load(path) as f:groups.append(dict(f))
        source[tag]=digest(path)
    data=dict(source=source,code=digest(Path(__file__)),stats=verify(join(groups)))
    p=OUT/"sight.json"
    if p.exists():assert read(p)==data
    elif not check:save(p,data)
    else:raise FileNotFoundError(p)
    print(data["stats"])
if __name__=="__main__":
    import sys
    run(sys.argv[1:]==["--check"])
