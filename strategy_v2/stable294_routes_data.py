"""CoverNet-inspired full-match route forecasting. Targets come from future *local* rival observations.
No referee states, policy names, seeds, true commands or future frames enter the forward pass.
https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/prediction/models/covernet.py
"""
from pathlib import Path
import sys
import numpy as np
from strategy_v2.stable294_data import ROOT,OUT,ARCHIVES,MODEL,digest,save,read
FOLDER=OUT/"routes"
DELAYS=(2,5,10)
def target(x):
    # All endpoints must be fresh in this diagnostic. Do not substitute an invisible robot at zero.
    xyz=x[:,:,2:4]*np.array([3.,1.],np.float32)
    fresh=(x[:,:,6]>.5)&np.isfinite(xyz).all(2)
    T=x.shape[1]-max(DELAYS)
    where=xyz[:,:T]
    future=np.stack([xyz[:,j:j+T] for j in DELAYS],2)
    valid=np.logical_and.reduce([fresh[:,j:j+T] for j in (0,*DELAYS)])
    return where,future,valid
def supervised(x):
    z=x[:,:-10].copy()
    if not np.isfinite(z).all():raise ValueError("features")
    return z
def nearest(delta,centers):
    # Mean of pointwise Euclidean distances from a complete 3-horizon trajectory.
    best=[]
    for lo in range(0,len(delta),4096):
        v=delta[lo:lo+4096,None]-centers
        cost=np.sqrt(v[...,0]**2+v[...,1]**2).mean(2)
        best.append(cost.argmin(1).astype("uint8"))
    return np.concatenate(best)
def source(exp,tag):
    path=ROOT/"results"/exp/tag
    p=path/"manifest.json";m=read(p)
    if digest(p)!=read(MODEL/"fit.json")["files"][exp+"/"+tag]["manifest"]:raise ValueError("archive")
    for fname,sha in m.get("files",{"data.npz":m.get("sha")}).items():assert digest(path/fname)==sha
    if exp=="whole294":
        with np.load(path/"prefix.npz") as h:board=h["board"];ix=(h["allocation"]==0).argmax(0)
        with np.load(path/"pass0.npz") as h:obs=h["tape"]
        with np.load(path/"pass1.npz") as h:obs[ix==1]=h["tape"][ix==1]
    else:
        with np.load(path/"data.npz") as f:obs=f["tape"];board=f["board"]
    if obs.shape!=(len(board),171,58):raise ValueError(obs.shape)
    return board,obs
def main():
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    FOLDER.mkdir(exist_ok=True)
    path=FOLDER/"training.npz"
    if path.exists():raise FileExistsError(path)
    groups=[source(*k) for k in ARCHIVES]
    board,x=[np.concatenate(g) for g in zip(*groups)]
    del groups
    assert set(board)==set(read(MODEL/"fit.json")["boards"])
    pos,fut,ok=target(x)
    delta=fut-pos[:,:,None]
    tr=ok&(board%5!=0)[:,None]
    r=np.random.default_rng(12301)
    q=delta.reshape(-1,6)[r.choice(np.flatnonzero(tr),120000,replace=False)]
    print("fit",x.shape,tr.sum(),ok.sum(),flush=True)
    with threadpool_limits(limits=2):
        model=MiniBatchKMeans(n_clusters=63,batch_size=2048,n_init=3,max_iter=70,random_state=418).fit(q)
    centers=np.concatenate([np.zeros((1,3,2),np.float32),model.cluster_centers_.reshape(-1,3,2)])
    label=np.full_like(ok,255,dtype="uint8")
    label[ok]=nearest(delta[ok],centers)
    np.savez(path,x=x,centers=centers,board=board,label=label)
    meta=dict(source=digest(Path(__file__)),data=digest(path),historical=digest(MODEL/"fit.json"),
              n=len(x),frames=int(ok.sum()),train=int(tr.sum()),val=int(ok.sum()-tr.sum()),horizons=list(DELAYS),
              dictionary="63 MiniBatchKMeans centroid paths on 120k training-only positions plus still. Select by mean pointwise Euclidean distance.")
    save(FOLDER/"training.json",meta)
    print(meta)
if __name__=="__main__":main()
