"""A read-only gold look-ahead, estimated only for actual G18 t=20 releases.
At 3.6 s read the last six local frames and five own requests, ending with tick 23.
The logged arena state is used for the targets exclusively. No motor authority.
"""
from pathlib import Path
import csv,sys
import numpy as np
from strategy_v2.g18_data import OUT,sha,read,put,join
from strategy_v2.g8_live import predict,read_model
from strategy_v2.watch_metric import auc
DEST=OUT.parent/"fuse294_gold"
TIMES=(20,24)
NAMES=("near","forward","four_ticks","winner","warn_ever")
def features(local,cmd,side):
    n=len(local)
    if not n or local.shape!=(n,6,28) or cmd.shape!=(n,5,2) or side.shape!=(n,):raise ValueError("gold history")
    if not np.isin(side,[0,1]).all() or not np.isfinite(local).all() or not np.isfinite(cmd).all():raise ValueError("invalid history")
    return np.column_stack((local.reshape(n,-1),cmd.reshape(n,-1),side)).astype(np.float32)

class Contact:
    def __init__(self):
        meta=read(DEST/"contact_fit.json")
        self.models={}
        for t in TIMES:
            file=DEST/("contact"+str(t)+".npz")
            if sha(file)!=meta["weights"][str(t)]:raise ValueError("wrong gold monitor")
            self.models[t]=read_model(file)
    def query(self,t,local,cmd,side,*,live,request):
        if t not in TIMES or request!=20 or not live:raise ValueError("only live immediate switches")
        x=features(np.asarray(local)[None],np.asarray(cmd)[None],np.array([side]))
        z=predict(x,self.models[t])[0]
        if not np.isfinite(z).all():raise ValueError("invalid prediction")
        return dict(zip(NAMES,z.tolist()))
def data(root,tag):
    stable=root.name=="stable294_gold"
    path=root/(tag+("_vision.npz" if stable else "_g18.npz"))
    h=read(root/"report.json")["archive"][tag]["vision"]["raw"] if stable else read(path.with_suffix(".json"))["digest"]
    assert sha(path)==h
    with np.load(path) as z:
        use=(z["route"]==20)&z["active"][:,24]
        if stable:use&=np.isin(z["role"],[1,2,3,4])
        ids=np.flatnonzero(use)
        assert z["valid"][ids].all()
        loc=z["local"][ids];cmd=z["cmd"][ids,:,0]
        side=z["side"][ids]
        keys={"x"+str(t):features(loc[:,t-20:t-14],cmd[:,t-5:t],side) for t in TIMES}
        # Future after the 3.60 s action up to the state at 5.40 s inclusive.
        future=np.arange(25,37)
        q=z["qpos"][ids][:,future,:4]
        gap=(q[:,:,2:]-q[:,:,:2])*(1-2*side[:,None,None])
        live=z["active"][ids][:,future]
        delay=z["delay"][ids]
        assert np.isin(delay,[0,1]).all()
        u=cmd[np.arange(len(ids))[:,None],future[None]-1-delay[:,None]].copy()
        vmax,lat=z["params"][ids,1:3].T
        u[:,:,1]=np.clip(u[:,:,1],-(vmax*lat)[:,None],(vmax*lat)[:,None])
        u*=np.minimum(1.,vmax[:,None]/np.maximum(1.e-8,np.linalg.norm(u,axis=2)))[:,:,None]
        proj=(gap*u).sum(2)/np.maximum(1.e-5,np.linalg.norm(gap,axis=2))
        near=(np.abs(gap)<=.315).all(-1)&live
        advance=near&(proj>.12)
        four=np.lib.stride_tricks.sliding_window_view(advance,4,axis=1).all(-1).any(-1)
        flags=z["foul_counts"][ids,side]
        target=np.column_stack((near.any(1),advance.any(1),four,z["winner"][ids]==side,(flags>0).any(-1))).astype(np.float32)
        assert (target[:,2]<=target[:,1]).all() and (target[:,1]<=target[:,0]).all()
        return dict(**keys,y=target,board=z["board"][ids],role=z["role"][ids],side=side,
                    noise=np.full(len(ids),int(tag=="noise")),index=ids+(1536 if tag=="noise" else 0))
def byroot(root):return join([data(root,t) for t in ("fixed","noise")])
def train():
    from strategy_v2.g8_fit import fitting
    old=byroot(OUT.parent/"stable294_gold")
    new=byroot(OUT)
    d=join([old,new])
    assert not set(old["board"]).intersection(new["board"])
    fit=dict(old=len(old["board"]),g18=len(new["board"]),boards=np.unique(d["board"]).tolist(),
             prior=d["y"].mean(0).tolist(),names=list(NAMES),weights={},code=sha(Path(__file__)))
    for t in TIMES:
        key=str(t)
        p,_=fitting("forest",d["x"+key],d["y"])
        f=DEST/("contact"+key+".npz")
        with f.open("xb") as file:np.savez_compressed(file,**p)
        fit["weights"][key]=sha(f)
    put(DEST/"contact_fit.json",fit)
    print(fit["old"],fit["g18"],fit["prior"])
def capture():
    d=byroot(DEST)
    assert not set(read(DEST/"contact_fit.json")["boards"]).intersection(d["board"])
    path=DEST/"pairs.csv"
    assert sha(path)==read(DEST/"verified.json")["files"]["pairs.csv"]
    with path.open("r",encoding="utf-8-sig",newline="") as f:rs=list(csv.DictReader(f))
    for j,k in enumerate(d["index"]):
        r=rs[k]
        assert all(int(r[q])==d[v][j] for q,v in (("role","role"),("side","side"),("gold_board","board")))
        assert int(r["route"])==20 and int(r["g18_alert"])==d["y"][j,-1]
    def val(k):return np.array([int(rs[i][k]) for i in d["index"]])
    d["used"]=(val("whole_valid")>0)&(val("whole_draw")>0)
    d["new"]=d["used"]&(val("whole_g18_alert")>val("whole_ppo_alert"))
    with (DEST/"contact_sample.npz").open("xb") as f:np.savez_compressed(f,**d)
    print(len(d["board"]),d["used"].sum(),d["new"].sum())
def check():
    model=Contact()
    fit=read(DEST/"contact_fit.json")
    assert fit["code"]==sha(Path(__file__))
    path=DEST/"contact_sample.npz"
    with np.load(path) as z:d=dict(z)
    out=dict(sample=sha(path),model=sha(DEST/"contact_fit.json"),groups={})
    p=[]
    for t in TIMES:
        x=d["x"+str(t)]
        v=predict(x,model.models[t])
        for j,row in enumerate(x):
            y=model.query(t,row[:168].reshape(6,28),row[168:178].reshape(5,2),int(row[-1]),live=True,request=20)
            assert np.allclose(list(y.values()),v[j],atol=1.e-6)
        p.append(v)
    for group,ok in (("four",np.isin(d["role"],[1,2,3,4])),("whole",d["used"]),("all",np.ones_like(d["used"]))):
        y=d["y"][ok]
        a,b=(z[ok] for z in p)
        def stats(v):
            return dict(estimated=v.mean(0).tolist(),brier=((v-y)**2).mean(0).tolist(),
                auc=[auc(v[:,i],y[:,i]>0) if np.unique(y[:,i]).size==2 else None for i in range(len(NAMES))])
        change=(b-y)**2-(a-y)**2
        rng=np.random.default_rng(24036)
        num=np.zeros((16384,len(NAMES)))
        den=np.zeros(16384)
        for tag in (0,1):
            subset=tag==d["noise"][ok]
            boards,ids=np.unique(d["board"][ok][subset],return_inverse=True)
            sample=rng.integers(0,len(boards),(len(den),len(boards)))
            den+=np.bincount(ids)[sample].sum(1)
            for j in range(len(NAMES)):num[:,j]+=np.bincount(ids,weights=change[subset,j])[sample].sum(1)
        out["groups"][group]=dict(n=len(y),events=y.sum(0).astype(int).tolist(),before=stats(a),after=stats(b),
           prior_brier=((np.array(fit["prior"])-y)**2).mean(0).tolist(),
           delta_ci=np.percentile(num/den[:,None],[2.5,97.5],axis=0).T.tolist())
        print(group,len(y),y.sum(0),np.round(stats(a)["brier"],4),np.round(stats(b)["brier"],4))
    out["incidents"]=[dict(board=int(d["board"][j]),role=int(d["role"][j]),side=int(d["side"][j]),
                     actual=d["y"][j].tolist(),before=p[0][j].tolist(),after=p[1][j].tolist()) for j in np.flatnonzero(d["new"])]
    put(DEST/"contact.json",out)
if __name__=="__main__":
    {"train":train,"capture":capture,"check":check}[sys.argv[1]]()
