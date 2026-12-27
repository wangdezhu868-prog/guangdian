"""Read-only late-match gate estimate. No score label is an input."""
from pathlib import Path
import numpy as np
from strategy_v2.stable294_far_data import FOLDER,MODEL,ROOT,OUT,digest,read,save,history,labels
from strategy_v2.stable294_data import IN
from strategy_v2.stable294_policy import arguments
from strategy_v2.lanes_live import session
class Estimate:
    def __init__(self):
        self.model=session(FOLDER,"gate.onnx",read(FOLDER/"model.json"),"onnx")
    def run(self,arg,late):
        y=self.model.run(None,arguments(arg,late))[0]
        if y.shape!=(len(arg["x"]),65) or not np.isfinite(y).all() or y.min()<0 or not np.allclose(y.sum(-1),1.,atol=1.e-5):
            raise ValueError("invalid score distribution")
        return y
    def report(self,arg,late):
        y=self.run(arg,late)
        if len(y)!=1:raise ValueError("one car")
        q=np.searchsorted(np.cumsum(y[0]),[.1,.5,.9])
        return dict(p_at_least_four=float(y[0,4:].sum()),points_p10_p50_p90=q.tolist(),top_bin="64+",
                   estimate_only=True)
def verify():
    path=FOLDER/"sample.npz";assert digest(path)==read(FOLDER/"model.json")["sample"]
    with np.load(path) as f:d=dict(f)
    a=Estimate()
    for j in (False,True):
        ix=d["h"][:,-1]==float(j)
        if any(ix):
            u={k:d[k][ix] for k in IN}
            y=a.run(u,j)
            np.testing.assert_allclose(y,d["points"][ix],atol=.0001)
            a.report({k:u[k][:1] for k in IN},j)
def predict(tag,model):
    path=OUT/tag
    assert digest(path/"data.npz")==read(path/"manifest.json")["sha"]
    keys=["first_act","side","mid_act","tape","board"]
    keys+=[k+p for k in ("mid_","") for p in ("ready","stage","tracks","x")]
    with np.load(path/"data.npz") as f:d={k:f[k] for k in keys}
    with np.load(path/"choices.npz") as f:parent=f["whole"]//3
    assert not set(d["board"])&set(read(MODEL/"fit.json")["boards"])
    z={}
    for late,k in enumerate(("mid","late")):
        arg,ok=history(d,bool(late))
        ix=np.arange(len(parent))
        if late:ix=ix*3+parent
        y=np.vstack([model.run({k:arg[k][a] for k in IN},bool(late)) for a in np.array_split(ix,12)])
        cum=y.cumsum(-1)
        z[k]=np.column_stack([y[:,4:].sum(1)]+[(cum>=v).argmax(1) for v in (.1,.5,.9)])
    np.savez_compressed(FOLDER/(tag+".npz"),**z)
def audit(check):
    verify()
    source={};merged=[]
    model=Estimate()
    for tag in ("fixed","noise"):
        if not check:predict(tag,model)
        a=FOLDER/(tag+".npz");b=OUT/tag/"sight.npz"
        source[tag]=[digest(a),digest(b)]
        with np.load(a) as x,np.load(b) as y:merged.append({**dict(x),**dict(y)})
    d={k:np.concatenate([t[k] for t in merged]) for k in merged[0]}
    stats={}
    for k in ("mid","late"):
        for scope in ("home","other"):
            ix=d[k+"_ok"]&(d[k+"_home"]==(scope=="home"))
            y=d[k+"_actual"][ix,1]
            t=y>=4
            p,lo,median,hi=d[k][ix].T
            def counts(c):
                pred=p>=c
                return dict(n=int(pred.sum()),tp=int((pred&t).sum()),fp=int((pred&~t).sum()),miss=int((~pred&t).sum()))
            stats[k+"_"+scope]=dict(n=len(t),brier=float(np.mean((p-t)**2)),mae=float(np.mean(abs(y-median))),
                expected_coverage=float(np.mean((lo<=y)&(y<=hi))),mean_width=float(np.mean(hi-lo)),
                at_half=counts(.5),at_eight=counts(.8))
    result=dict(source=source,model=digest(FOLDER/"model.json"),code=digest(Path(__file__)),stats=stats)
    p=FOLDER/"report.json"
    if p.exists():assert read(p)==result
    elif check:raise FileNotFoundError(p)
    else:save(p,result)
    print(stats["mid_home"],stats["late_home"])
if __name__=="__main__":
    import sys
    audit(sys.argv[1:]==["--check"])
