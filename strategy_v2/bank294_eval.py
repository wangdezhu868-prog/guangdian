"""Added information after a home-score audit. Exploratory only, never using ideal optical labels for decisions."""
import numpy as np
from pathlib import Path
from strategy_v2.bank294 import OUT,ROOT,Scores,interpret,history,read,save,digest,LOCK
from strategy_v2.fuse294_optics import collect,actions,MODES,SOURCES
from strategy_v2.pulse_data import join
from strategy_v2.watch_metric import estimate
KEYS=("memory","last")
def fields(src,t):
    d=collect(src,t)
    p=ROOT/"results"/src/t
    with np.load(p/"data.npz") as f:
        base={k:f[k] for k in ("side","first_act","mid_act","tape","mid_x","mid_tracks","mid_stage","mid_ready")}
    arg,_=history(base)
    for key in KEYS:
        d[key]=interpret(Scores(key).predict(arg))
    d["flow"]=arg["x"][:,-1,10:12]*20.
    return d

def inp(d,k):
    if k=="local":return d["fields"]
    v=d[k]
    return np.column_stack((d["fields"],v,v[:,0]-v[:,1],v[:,4]-v[:,5])).astype("f")

def main():
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    want=read(LOCK)
    assert want["decision"]==digest(Path(__file__))
    learn=join([fields(src,t) for src in SOURCES for t in ("fixed","noise")])
    d=join([fields("fuse294",t) for t in ("fixed","noise")])
    assert set(learn["board"]//10000).isdisjoint(want["fit_cohorts"])
    assert set(d["board"]).isdisjoint(learn["board"])
    assert set(d["board"]//10000).isdisjoint(want["fit_cohorts"])
    games=[]
    for tag in ("fixed","noise"):
        root=ROOT/"results/fuse294"/tag
        assert digest(root/"outcomes.npz")==read(root/"results.json")["outcomes"]
        with np.load(root/"outcomes.npz") as f:games.append(dict(f))
    g=join(games)
    assert np.array_equal(g["board"],d["board"])
    ok=learn["ok"]
    m=(g["role"]<8)&g["valid"].all(1)&d["scope"]
    i=np.arange(len(m))
    true=np.column_stack((d["ours"],d["remote"]))
    metrics={}
    for k in ("flow",*KEYS):
        obs=d[k][:,:2]
        metrics[k]=dict(mae=abs(true[m]-obs[m]).mean(0).tolist(),
             miss=((true[m]>=4)&(obs[m]<3.5)).sum(0).tolist(),false=((true[m]<4)&(obs[m]>=3.5)).sum(0).tolist(),
             sign=float((np.sign(true[m,0]-true[m,1])==np.sign(obs[m,0]-obs[m,1])).mean()))
    choices={}
    with threadpool_limits(limits=1):
        for key in ("local",*KEYS):
            x=inp(learn,key)
            scores=[]
            for seed in (47613,83021):
                net=ExtraTreesRegressor(n_estimators=128,max_features=.55,min_samples_leaf=12,
                          max_depth=15,random_state=seed,n_jobs=2)
                net.fit(x[ok],learn["values"][ok])
                scores.append(net.predict(inp(d,key)))
            q=np.mean(scores,0)
            q[i,d["anchor"]]=0.
            select=np.where(d["scope"]&(q.max(1)>.025),q.argmax(1),d["anchor"])
            choices[key]=d["codes"][i,select]
    assert np.array_equal(choices["local"],actions(d,"local"))
    comparison={}
    for k,c in choices.items():
        col=dict(count=m,total=m)
        for other,base in choices.items():
            for variable in ("win","match_alert","points"):
                col[other+"_"+variable]=(g[variable][i,c].astype(float)-g[variable][i,base])*m
        comparison[k]=dict(wins=int(g["win"][i,c][m].sum()),alerts=int(g["match_alert"][i,c][m].sum()),
             choices=np.bincount(c[m]//3,minlength=3).tolist(),effects=estimate(g["board"],col))
    out=dict(n=int(m.sum()),metrics=metrics,choices=comparison,sklearn=sklearn.__version__,
        data=digest(LOCK),models={k:digest(OUT/(k+".json")) for k in KEYS})
    if (OUT/"report.json").exists():assert read(OUT/"report.json")==out
    else:
        np.savez_compressed(OUT/"predictions.npz",**choices,scope=m,board=g["board"],truth=true,
           memory_obs=d["memory"],last_obs=d["last"],local_estimate=d["flow"])
        save(OUT/"report.json",out)
    print(metrics,{k:(x["wins"],x["alerts"]) for k,x in comparison.items()})
if __name__=="__main__":main()
