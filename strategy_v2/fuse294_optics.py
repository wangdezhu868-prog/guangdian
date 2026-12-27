"""OFFLINE VALUE OF INFORMATION ONLY. Never import from a controller.
Train on older archives only. Current 105 decision and the same frozen 111 feedback schedule
are paired on every alternative. Idealized visibility uses true geometry; it is not sensor data.
"""
import sys
from pathlib import Path
import numpy as np
from strategy_v2.fuse294_fields import ROOT,OUT,PRIOR,history,design,restore,infer,select,read,save,digest,join
from strategy_v2.both294_data import in_goal
from strategy_v2.watch_metric import estimate
from hardware_v3.far_gate.optics import blocked,project
F=OUT/"optics"
LOCK=F/"lock.json"
MODES=("local","hq","remote","both")
SOURCES=("reply294","stable294")
def protocol():
    return dict(sources={s+"/"+t:digest(ROOT/"results"/s/t/"manifest.json") for s in SOURCES for t in ("fixed","noise")},
        code=digest(Path(__file__)),optics=digest(ROOT.parent/"hardware_v3/far_gate/optics.py"),
        test=digest(OUT/"design.json"),modes=list(MODES),seeds=[47613,83021],
        focus="Exploratory only. 105s ready, home x<480 |y|<=260, external, all leaves valid. Hold the baseline 111 policy fixed, not its action. Compare each augmented model to local under shared gold and report aggregate win, alerts and regular credit. 16384 layout bootstrap.",
        hq="Camera height 240 pitch 6, offset 116. Require center and eight rim samples, nominal field, unblocked by a 294 x 294 x 140 mm solid opponent. No other occluder, perfect recognition and goal membership for passed pieces. Evaluate proxy, never claim sensor performance.")
def optical(d):
    s=d["side"].astype(int)
    p=d["mid_position"][:,0]
    m=d["first_mm"][:,-1].astype(float)
    if not np.allclose(m[:,4:],(p*1000).reshape(len(s),-1),atol=.501):raise ValueError("asynchrony")
    c=m[:,:4].reshape(-1,2,2);ids=np.arange(len(s))
    me=c[ids,s];rival=c[ids,1-s]
    target=in_goal(p,d["color"])&(d["color"]!=s[:,None]+1)
    v=d["value"]
    true=(target*v).sum(1)
    assert np.array_equal(true,d["mid_info"][:,0,3])
    i,j=np.nonzero(target)
    dx,dy=(p[i,j]*1000-me[i]).T
    rx,ry=(rival[i]-me[i]).T
    sign=1-2*s[i]
    x,y=sign*dx-116,-sign*dy
    good=x>33.5
    for angle in [None,*np.arange(8)*np.pi/4]:
        xx=x if angle is None else x+33.5*np.cos(angle)
        yy=y if angle is None else y+33.5*np.sin(angle)
        u,w=project("HQ16",np.maximum(.1,xx),yy)
        good&=(u>=0)&(u<4056)&(w>=0)&(w<3040)&(~blocked(xx,yy,sign*rx-116,-sign*ry,240,140))
    observed=np.bincount(i[good],weights=v[i[good],j[good]],minlength=len(s))
    assert (observed<=true).all()
    return observed,true

def collect(src,tag):
    f=ROOT/"results"/src/tag
    assert digest(f/"data.npz")==read(f/"manifest.json")["sha"]
    keys=["side","board","role","tape","first_act","points","risk","first_base","color","value",
          "mid_position","mid_info","first_mm","mid_act"]
    with np.load(f/"data.npz") as z:
        d={k:z[k] for k in keys+[k+p for k in ("mid_","") for p in ("x","tracks","stage","ready")]}
    paths=[]
    for late in (False,True):
        arg,fresh=history(d,late)
        v=infer(design(arg),restore("late" if late else "greedy"))
        paths.append(select(v,fresh))
        if not late:
            x=arg["x"][:,-1];p=arg["p"]
            q=arg["x"][:,0]
            active=fresh.copy()
            base=np.column_stack([x[:,:20],x[:,58:62],q[:,:8],arg["h"],v,p.sum(1),p.max(1)])
    r=np.arange(len(x))
    home=(x[:,0]<.16)&(abs(x[:,1])<=.26)
    codes=3*np.arange(3)[None]+paths[1].reshape(-1,3)
    prefix=paths[0]
    ref=codes[r,prefix]
    with np.load(f/"choices.npz") as z:assert np.array_equal(ref,z["whole"])
    prob=d["points"][r[:,None],codes]
    valid=(d["points"]>=0).all(1)
    warnings=(d["risk"][r[:,None],codes]>d["first_base"][:,None,4:7]).any(-1)
    value=prob-.15*warnings
    hq,remote=optical(d)
    return dict(fields=base.astype("f"),hq=hq,remote=remote,ours=d["mid_info"][:,0,2],
        obs=x[:,10]*20,anchor=prefix,values=value-value[r,prefix,None],board=d["board"],
        scope=home&active,ok=valid,role=d["role"],codes=codes)

def features(m,d):
    x=d["fields"]
    if m=="local":return x
    other=d["hq" if m=="hq" else "remote"]
    own=d["ours"] if m=="both" else d["obs"]
    return np.column_stack([x,other,other>=4,own,own-other]).astype("f")
def train():
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    import sklearn
    F.mkdir(exist_ok=True)
    if LOCK.exists():raise FileExistsError(LOCK)
    spec=protocol()
    sample=join([collect(s,t) for s in SOURCES for t in ("fixed","noise")])
    tr=sample["ok"]
    test=read(OUT/"design.json")["sets"]
    boards=np.unique(sample["board"])
    assert all(not set(range(seed,seed+n))&set(boards) for seed,_,n in test.values())
    models={}
    with threadpool_limits(limits=1):
        for m in MODES:
            x=features(m,sample)
            bags=[]
            for seed in spec["seeds"]:
                reg=ExtraTreesRegressor(n_estimators=128,max_features=.55,min_samples_leaf=12,
                    max_depth=15,random_state=seed,n_jobs=3)
                reg.fit(x[tr],sample["values"][tr])
                bags.extend([t.tree_ for t in reg.estimators_])
            count=np.array([a.node_count for a in bags])
            w={}
            for name in ("children_left","children_right","threshold","feature","value"):
                w[name]=np.concatenate([getattr(a,name) for a in bags])
            path=F/(m+".npz")
            np.savez_compressed(path,**w,count=count)
            t=x[::79]
            np.testing.assert_allclose(score(w,count,t)[128:].mean(0),reg.predict(t),atol=1.e-7)
            models[m]=digest(path)
            print(m,len(t),flush=True)
    save(LOCK,dict(protocol=spec,sklearn=sklearn.__version__,models=models,n=int(tr.sum()),boards=boards.tolist()))

def score(w,count,x):
    start=np.cumsum(count)-count
    z=start[:,None]+np.zeros((1,len(x)),np.int64)
    for j in range(15):
        leaf=w["children_left"][z]<0
        col=w["feature"][z]
        nxt=np.where(x[np.arange(len(x))[None],col]<=w["threshold"][z],w["children_left"][z],w["children_right"][z])
        z=np.where(leaf,z,start[:,None]+nxt)
    assert (w["children_left"][z]<0).all()
    return w["value"][z,: ,0]

def actions(d,m):
    path=F/(m+".npz")
    assert digest(path)==read(LOCK)["models"][m]
    with np.load(path) as f:w=dict(f)
    q=np.vstack([score(w,w["count"],v).mean(0) for v in np.array_split(features(m,d),12)])
    ix=np.arange(len(q))
    q[ix,d["anchor"]]=0.
    choice=np.where((q.max(1)>.025)&d["scope"],q.argmax(1),d["anchor"])
    return d["codes"][ix,choice]
def evaluate():
    assert read(LOCK)["protocol"]==protocol()
    d=join([collect("fuse294",t) for t in ("fixed","noise")])
    assert not set(d["board"])&set(read(LOCK)["boards"])
    path=[]
    for t in ("fixed","noise"):
        with np.load(OUT/t/"outcomes.npz") as z:path.append(dict(z))
    g=join(path)
    assert np.array_equal(g["board"],d["board"])
    r=np.arange(len(d["board"]))
    paths={m:actions(d,m) for m in MODES}
    paths["whole"]=d["codes"][r,d["anchor"]]
    mask=d["scope"]&(d["role"]<8)&g["valid"].all(1)
    metrics=dict(n=int(mask.sum()),true4=int((mask&(d["remote"]>=4)).sum()),seen4=int((mask&(d["hq"]>=4)).sum()),
        visible=int(d["hq"][mask].sum()),total=int(d["remote"][mask].sum()),scores={})
    for m,c in paths.items():
        extra=dict(count=mask,total=mask)
        for ref in ("whole","local"):
            for k in ("win","points","match_alert"):
                extra[ref+"_"+k]=(g[k][r,c].astype(float)-g[k][r,paths[ref]])*mask
        metrics["scores"][m]=dict(changed=int((mask&(c!=paths["local"])).sum()),wins=int(g["win"][r,c][mask].sum()),
              choices=np.bincount(c[mask]//3,minlength=3).tolist(),effects=estimate(d["board"],extra))
    dest=F/"report.json"
    if dest.exists():assert read(dest)==metrics
    else:save(dest,metrics)
    print({k:v["wins"] for k,v in metrics["scores"].items()},metrics["n"])
if __name__=="__main__":
    if sys.argv[1]=="train":train()
    elif sys.argv[1]=="eval":evaluate()
    else:raise SystemExit("train | eval")
