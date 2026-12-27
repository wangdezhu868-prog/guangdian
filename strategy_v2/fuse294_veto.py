"""Secondary gold decision using the restricted policy-tree search of Zhou, Athey & Wager.
https://arxiv.org/abs/1810.04778 and https://github.com/grf-labs/policytree
Here paired, actually simulated actions give both rewards. No imputation or nuisance
weighting. Train only on the archived out-of-fold accepted offers, never on G18 test.
"""
from pathlib import Path
import sys
import numpy as np
from strategy_v2.g18_data import OUT,read,sha,put
from strategy_v2.g18_live import score
DEST=OUT.parent/"fuse294_gold"
MODEL=DEST/"veto.json"
NAMES=["net_win","net_warning","recover","lose","new_warning","clear_warning"]+[
       tag+"_"+t for t in ("600","1200","2400") for tag in ("both","change")]
def design(effect,response):
    ef=np.asarray(effect);rx=np.asarray(response)
    if ef.ndim!=2 or ef.shape[1]!=6 or rx.shape!=(len(ef),42):raise ValueError("G18 predictions")
    if not np.isfinite(rx).all() or rx.min(initial=0)<-.0001 or rx.max(initial=0)>1.0001:raise ValueError("invalid reaction")
    xx=np.column_stack((ef,rx.reshape(len(ef),3,14)[:,:,12:].reshape(len(ef),6))).astype("f")
    if not np.isfinite(xx).all() or (np.abs(xx)>1.0001).any() or (xx[:,2:]<-.0001).any():raise ValueError("bad probability")
    return xx
def leaf(s,n):
    return max(0,int(s)),dict(accept=bool(s>0),n=int(n),sum=int(s))
def search(x,reward,min_size=30,depth=2):
    """Exact binary tree search to depth 2. Sorted prefix sums solve each child stump."""
    n=len(x)
    best=leaf(reward.sum(),n)
    if depth==0 or n<2*min_size:return best
    if depth==1:
        order=np.argsort(x,axis=0,kind="stable")
        y=np.take_along_axis(x,order,axis=0)
        sums=reward[order].cumsum(0)[:-1]
        total=reward.sum()
        val=np.maximum(sums,0)+np.maximum(total-sums,0)
        val[y[:-1]==y[1:]]=-1
        val[:min_size-1]=-1
        val[n-min_size:]=-1
        i,j=np.unravel_index(np.argmax(val),val.shape)
        if val[i,j]>best[0]:
            best=int(val[i,j]),dict(j=int(j),cut=float(y[i,j]),left=leaf(sums[i,j],i+1)[1],
                       right=leaf(total-sums[i,j],n-1-i)[1])
        return best
    for j in range(x.shape[1]):
        order=x[:,j].argsort(kind="stable")
        v=x[order,j]
        for i in np.flatnonzero(v[:-1]<v[1:])+1:
            if i<min_size or n-i<min_size:continue
            a,b=order[:i],order[i:]
            l,tl=search(x[a],reward[a],min_size,depth-1)
            r,tr=search(x[b],reward[b],min_size,depth-1)
            if l+r>best[0]:best=l+r,dict(j=j,cut=float(v[i-1]),left=tl,right=tr)
    return best
def decide(x,m):
    if "accept" in m:return np.full(len(x),m["accept"],bool)
    return np.where(x[:,m["j"]]<=m["cut"],decide(x,m["left"]),decide(x,m["right"]))
def review(allowed,effect,response,model):
    x=design(effect,response)
    gate=np.asarray(allowed)
    if gate.shape!=(len(x),) or gate.dtype!=bool:raise ValueError("G18 action")
    return gate&decide(x,model)
def run():
    fit=read(OUT/"fit.json")
    f=OUT/"predictions.npz"
    assert fit["predictions"]==sha(f)
    with np.load(f) as z:
        offer=z["first"]>0
        known=offer&(z["board"]%5!=0)
        assert known.sum()==765 and (offer&~known).sum()==191
        assert set(z["fold"][known])=={0,1,2,3}
        ok=offer&(score(z["effect"],fit["rule"])>fit["rule"]["cut"])
        x=design(z["effect"],z["mind"])
        rewards=z["outcome"].astype(int)
        assert np.array_equal(rewards[:,4],rewards[:,1]>0)
        objective=4*rewards[:,0]-3*rewards[:,4]
        train=ok&known
        models={}
        for name,n in (("with_response",12),("effect_only",6)):
            gain,m=search(x[train,:n],objective[train])
            accepted=review(ok,z["effect"],z["mind"],m)
            assert objective[accepted&train].sum()==gain
            hold=accepted&~known
            detail=dict(tree=m,gain=gain,train_accept=int((accepted&train).sum()),check=int(hold.sum()),
                    check_deltas=rewards[hold].sum(0).tolist())
            models[name]=detail
            print(name,detail,flush=True)
        d=dict(fit=sha(OUT/"fit.json"),source=sha(Path(__file__)),fields=NAMES,
            method="Depth 2 exhaustive tree. Leaves >=30. OOF accepted G18 only. Delta win minus 0.75 times new warning. No credit for clearing a warning. PPO on ties.",
            n=int(train.sum()),training_layouts=int(len(np.unique(z["board"][train]))),models=models)
    put(MODEL,d)
if __name__=="__main__":run()
