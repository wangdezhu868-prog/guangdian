"""Train-only transform and ridge fits. Select architecture by validation accuracy."""
import os
os.environ.update(NUMBA_NUM_THREADS="4",OPENBLAS_NUM_THREADS="3",MKL_NUM_THREADS="3")
from itertools import combinations
from time import monotonic
from numba import njit,prange
import numpy as np
from strategy_v2.rocket_core import OUT,SRC,TICKS,KEYS,read,save,digest,feature,sigmoid_multiclass

ALPHAS=(1.,100.,1000.,5000.,20000.,100000.)
POOLS={"local":np.arange(32),"rival":np.array([0,1,2,3,4,5,6,7,8,21,22,23]),
       "motion":np.array([2,3,4,5,6,21,22,23])}


@njit
def response(x,ch,d,weights):
    t=len(x)
    s=np.zeros(t+d*8,np.float64)
    for c in ch:
        if c>=0:
            for u in range(t):
                s[4*d+u]+=x[u,c]
    r=np.zeros(t,np.float64)
    for j in range(9):
        for u in range(t):
            r[u]+=s[j*d+u]*weights[j]
    return r


@njit(parallel=True)
def transform(x,ch,d,w,pad,off,bias):
    rows=np.empty((len(x),len(bias)),np.float64)
    for i in prange(len(x)):
        for k in range(len(d)):
            r=response(x[i],ch[k],d[k],w[k])
            a=4*d[k]*pad[k]
            for b in range(off[k],off[k+1]):
                count=0
                for u in range(a,len(r)-a):
                    if r[u]>bias[b]:
                        count+=1
                rows[i,b]=count/(len(r)-2*a)
    return rows


def make(z,pool,seed,budget=5040):
    rng=np.random.default_rng(seed)
    t=z.shape[1]
    n=budget//84
    nmax=min(n,12)
    d,count=np.unique(np.geomspace(1.,(t-1)/8,nmax).astype(int),return_counts=True)
    count=(count*n/nmax).astype(int)
    count[:n-count.sum()]+=1
    step=d.repeat(84)
    c=len(step)
    off=np.r_[0,np.cumsum(count.repeat(84))]
    pad=(np.arange(c)+np.arange(c)//84)%2
    w=np.full((84,9),-1.)
    for i,triple in enumerate(combinations(range(9),3)):
        w[i,list(triple)]=2.
    w=np.tile(w,(len(d),1))
    channel=np.full((c,9),-1,np.int32)
    q=np.mod(np.arange(1,off[-1]+1)*((1+np.sqrt(5))/2),1.)
    bias=np.zeros(off[-1])
    for k in range(c):
        width=int(2**rng.uniform(0,np.log2(min(len(pool),9)+1)))
        channel[k,:width]=rng.choice(pool,width,replace=False)
        r=response(z[rng.integers(len(z))],channel[k],step[k],w[k])
        sl=slice(off[k],off[k+1])
        bias[sl]=np.quantile(r,q[sl])
    return dict(channel=channel,step=step,weight=w,pad=pad,offset=off,bias=bias)


def ridge(features,truth,n):
    a=features[:n]
    mu=a.mean(0)
    scale=a.std(0)
    scale[scale<1.e-7]=1.
    x=(a-mu)/scale
    y=np.eye(8)[truth]
    y-=y.mean(0)
    gram=x@x.T
    val=((features[n:]-mu)/scale)@x.T
    idx=np.arange(n)
    for alpha in ALPHAS:
        matrix=gram.copy()
        matrix[idx,idx]+=alpha
        dual=np.linalg.solve(matrix,y)
        coef=(x.T@dual)/scale[:,None]
        yield alpha,val@dual,coef,-mu@coef


def score(scores,truth):
    tgrid=np.geomspace(.015,2.,52)
    q=np.arange(len(truth))
    def nll(t):
        return float(-np.log(sigmoid_multiclass(scores/t)[q,truth].clip(1.e-15)).mean())
    temp=min(tgrid,key=nll)
    return float((scores.argmax(1)==truth).mean()),nll(temp),float(temp)


def fit():
    if (OUT/"lock.json").exists():
        raise FileExistsError("Frozen heads already exist")
    src=read(OUT/"source.json")
    route=read(SRC/"model"/"route.json")
    assert route["roles"]==src["roles"]
    arrays=[]
    for name in ("train","val"):
        path=OUT/(name+".npz")
        assert digest(path)==src["hashes"][name]
        with np.load(path) as f:
            arrays.append(dict(f))
    train,val=arrays
    assert np.all(train["split"]<6) and np.all(val["split"]==6)
    assert not set(train["board"])&set(val["board"])
    n=len(train["x"])
    rows=[]
    start=monotonic()
    best=None
    for family,cols in POOLS.items():
        scores={a:[] for a in ALPHAS}
        heads=[]
        for tick in TICKS:
            raw=np.concatenate([r["x"][:,:tick//2+1] for r in arrays]).astype(np.float64)
            mean=raw[:n].mean((0,1))
            scale=raw[:n].std((0,1)).clip(.075)
            z=np.ascontiguousarray((raw-mean)/scale)
            m=make(z[:n],cols,12687+tick)
            m.update(mean=mean,scale=scale)
            x=transform(z,*[m[k] for k in KEYS[2:]])
            np.testing.assert_allclose(feature(raw[n],m),x[n],atol=1e-9)
            weights={}
            for a,s,b,c in ridge(x,train["role"],n):
                scores[a].append(s)
                weights[a]=(b,c)
            heads.append((m,weights))
            print(family,tick,round(monotonic()-start,1),flush=True)
        for a in ALPHAS:
            matrix=np.stack(scores[a],1).reshape(-1,8)
            accuracy,nll,temp=score(matrix,np.repeat(val["role"],len(TICKS)))
            row=dict(family=family,alpha=a,temperature=temp,accuracy=accuracy,nll=nll)
            rows.append(row)
            if best is None or (accuracy,-nll)>(best["accuracy"],-best["nll"]):
                best=row
                for tick,(m,weights) in zip(TICKS,heads):
                    b,c=weights[a]
                    np.savez_compressed(OUT/f"head_{tick}.npz",**m,coef=b,intercept=c,temperature=temp)
        print("best",best,flush=True)
    path=OUT/"lock.json"
    save(path,dict(winner=best,grid=rows,roles=route["roles"],payoff=route["payoff"],
        source=digest(OUT/"source.json"),route=digest(SRC/"model"/"route.json"),
        fit=digest(OUT.parents[1]/"rocket_fit.py"),core=digest(OUT.parents[1]/"rocket_core.py"),
        criterion="Max validation pooled accuracy then minimum calibrated validation NLL, one shared alpha, feature family and temperature for all seven prefix-specific ridge models.",
        artifacts={p.name:digest(p) for p in sorted(OUT.glob("head_*.npz"))}))
    print("Frozen",best,round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    fit()
