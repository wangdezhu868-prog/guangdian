"""All rows come from runs of both original and revised gold policy. Only restrict G18."""
import csv,sys
import numpy as np
from pathlib import Path
from strategy_v2.fuse294_veto import sha,read,review,MODEL,DEST,OUT,put,score

def extract(folder):
    obj=read(folder/"verified.json")
    file=folder/"pairs.csv"
    assert sha(file)==obj["files"]["pairs.csv"]
    with file.open("r",encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    regular=folder==DEST
    def column(name):
        return np.array([int(row[name]) for row in rows])
    def pair(k):
        return np.column_stack([column(a+k) for a in ("ppo_","g18_")])
    parts=[]
    for tag in ("fixed","noise"):
        path=folder/(tag+"_g18.npz")
        assert sha(path)==read(path.with_suffix(".json"))["digest"]
        with np.load(path) as f:
            parts.append({k:f[k] for k in ("expected","response","route","board","side","role","winner","foul_counts","offered","valid")})
    d={k:np.concatenate([q[k] for q in parts]) for k in parts[0]}
    n=len(d["board"])
    assert n==len(rows) and d["valid"].all()
    assert not set(read(OUT/"fit.json")["boards"]).intersection(d["board"])
    assert np.array_equal(d["board"],column("gold_board" if regular else "board"))
    assert np.array_equal(d["side"],column("side"))
    assert np.array_equal(d["route"],column("route" if regular else "taken"))
    assert np.array_equal(d["offered"],column("offered"))
    assert np.array_equal(d["route"]>0,(d["offered"]>0)&(score(d["expected"],read(OUT/"fit.json")["rule"])>0))
    if regular:assert np.array_equal(column("role"),d["role"])
    else:assert all(r["role"]==("ppo","br2","br3","raid")[i] for r,i in zip(rows,d["role"]))
    win=pair("win" if regular else "wins")
    alert=pair("warn" if regular else "flags")
    assert np.array_equal(win[:,1],d["winner"]==d["side"])
    assert np.array_equal(alert[:,1]>0,(d["foul_counts"][np.arange(n),d["side"]]>0).any(1))
    is_draw=(column("whole_draw")>0) if regular else np.ones(n,bool)
    eligible=(column("whole_valid")>0) if regular else np.ones(n,bool)
    if regular:
        win,alert=[np.column_stack([column("whole_"+a+"_"+k) for a in ("ppo","g18")]) for k in ("win","alert")]
    possible=(d["route"]>0)&is_draw
    assert np.array_equal(win[eligible&~possible,0],win[eligible&~possible,1])
    assert np.array_equal(alert[eligible&~possible,0]>0,alert[eligible&~possible,1]>0)
    return {k:v[eligible] for k,v in dict(board=d["board"],side=d["side"],offered=possible,win=win,
        warn=(alert>0).astype(int),effect=d["expected"],response=d["response"],noise=np.arange(n)>=n//2).items()}

def evalset(d):
    base=d["offered"]
    result={}
    for label,m in {"G18":None,**read(MODEL)["models"]}.items():
        take=base if m is None else review(base,d["effect"],d["response"],m["tree"])
        def diff(name):return (d[name][:,1]-d[name][:,0])*take
        diff_w=diff("win");diff_r=diff("warn")
        values=np.column_stack((diff_w,diff_r,diff_w-(d["win"][:,1]-d["win"][:,0])*base))
        rng=np.random.default_rng(181)
        sums=np.zeros((16384,3));den=np.zeros(16384)
        domain=[]
        for noise in (0,1):
            keep=d["noise"]==noise
            ids,order=np.unique(d["board"][keep],return_inverse=True)
            assert len(ids)==96
            sample=rng.integers(0,len(ids),size=(len(den),len(ids)))
            den+=np.bincount(order)[sample].sum(1)
            for j in range(3):
                sums[:,j]+=np.bincount(order,weights=values[keep,j])[sample].sum(1)
            domain.append([int(diff_w[keep].sum()),int(diff_r[keep].sum())])
        result[label]=dict(n=len(take),accepted=int(take.sum()),
            win=int(d["win"][:,0].sum()+diff_w.sum()),alerts=int(d["warn"][:,0].sum()+diff_r.sum()),
            gain=int(diff_w.sum()),flag=int(diff_r.sum()),recovered=int((diff_w>0).sum()),lost=int((diff_w<0).sum()),
            new=int((diff_r>0).sum()),cleared=int((diff_r<0).sum()),by_domain=domain,
            pp=(values.mean(0)*100).tolist(),interval=np.percentile(100*sums/den[:,None],[2.5,97.5],axis=0).T.tolist())
    return result
def main(replay=False):
    meta=read(MODEL)
    assert meta["fit"]==sha(OUT/"fit.json") and meta["source"]==sha(Path(__file__).with_name("fuse294_veto.py"))
    res={}
    for folder in (OUT,DEST):
        path=DEST/("veto_"+folder.name+".npz")
        if not replay:
            d=extract(folder)
            if path.exists():
                with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in d.items())
            else:np.savez_compressed(path,**d)
        with np.load(path) as z:d=dict(z)
        r=evalset(d)
        a=r["G18"]
        assert (a["n"],a["gain"],a["flag"])==((1536,10,-7) if folder==OUT else (3059,12,15))
        res[folder.name]=dict(rows=r,raw=sha(path))
        for k,z in r.items():print(folder.name,k,z["accepted"],z["gain"],z["flag"],z["by_domain"],np.round(z["interval"][0],3))
    put(DEST/"veto_score.json",dict(model=sha(MODEL),code=sha(Path(__file__)),results=res))
if __name__=="__main__":main("--replay" in sys.argv)
