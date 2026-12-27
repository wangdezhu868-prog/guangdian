"""Post-hoc board bootstrap for observational corrections, independent from controller selection."""
import numpy as np
from strategy_v2.pulse_update import dataset,predict,load
from strategy_v2.pulse_data import MODEL,OUT,read,save,digest,ROOT
from strategy_v2.watch_metric import auc

def stats(p,q,y,ids):
    """Paired weights stay identical for both candidate arms, colors and rivals of one layout."""
    a,b=p[:,:5],q[:,:5]
    delta=np.stack(((b.argmax(1)==y[:,:5].argmax(1)).astype(float)-(a.argmax(1)==y[:,:5].argmax(1)),
            ((b-y[:,:5])**2).sum(1)-((a-y[:,:5])**2).sum(1),
            (q[:,5]-y[:,5])**2-(p[:,5]-y[:,5])**2),1)
    _,board=np.unique(ids,return_inverse=True)
    n=int(board.max())+1
    gen=np.random.default_rng(250499)
    counts=gen.multinomial(n,np.full(n,1./n),size=16384)
    total=np.zeros((n,4))
    np.add.at(total,board,np.c_[np.ones(len(board)),delta])
    rows=counts@total
    def entry(x,r):return dict(diff=float(x),ci=np.percentile(r,[2.5,97.5]).tolist())
    out=dict(n=len(y),boards=n)
    for j,k in enumerate(("direction_accuracy","direction_brier","change_brier")):
        out[k]=entry(delta[:,j].mean(),rows[:,j+1]/rows[:,0])
    # AUC is based on positive/negative pairs. Count the pairs by board and aggregate
    # with the same bootstrap draw. This retains the half-credit for tied scores.
    def pairwise(v,truth):
        yes=np.flatnonzero(truth);no=np.flatnonzero(~truth)
        v1=v[yes,None];v0=v[None,no]
        val=(v1>v0)+.5*(v1==v0)
        z=np.zeros((n,n))
        np.add.at(z,(board[yes,None],board[None,no]),val)
        assert abs(z.sum()/len(yes)/len(no)-auc(v,truth))<1.e-9
        return z
    for j,label in enumerate(("change_auc","back_only_auc","leave_only_auc"),5):
        truth=y[:,j].astype(bool)
        diff=pairwise(q[:,j],truth)-pairwise(p[:,j],truth)
        yes=counts@np.bincount(board[truth],minlength=n)
        no=counts@np.bincount(board[~truth],minlength=n)
        keep=(yes>0)&(no>0)
        r=((counts@diff)*counts).sum(1)[keep]/(yes[keep]*no[keep])
        out[label]=entry(auc(q[:,j],truth)-auc(p[:,j],truth),r)
        out[label]["replicates"]=len(r)
    return out
def main():
    prior,a,b,y=dataset("noise")
    base=predict(a,load(MODEL,0));new=predict(b,load(MODEL))
    with np.load(OUT/"noise/selected.npz",allow_pickle=False) as f:
        use=(f["role"]<8)&f["valid"].all((1,2))&(f["act"][:,0,1]==1)
        i=np.repeat(np.flatnonzero(use),2)
        board=f["board"][i]
    with np.load(OUT/"noise/data.npz",allow_pickle=False) as f:
        arm=np.tile([1,2],use.sum())
        v=f["local"][i,0,arm,:9:8,:7]
        ok=((v[:,:,2]>=0)&(v[:,:,6]>=0)&(v[:,:,6]<.45)).all(1)
        unique=(arm==1)|(f["option"][i,0,1]!=f["option"][i,0,2])
    assert len(y)==ok.sum()
    expected=read(OUT/"update.json")
    pick=unique[ok]
    out=dict(source=digest(ROOT/"pulse_intervals.py"),reference=digest(OUT/"update.json"),
         vs_base=stats(base,new,y,board[ok]),vs_prior=stats(prior,new,y,board[ok]),
         distinct_vs_base=stats(base[pick],new[pick],y[pick],board[ok][pick]))
    assert abs(out["vs_base"]["change_auc"]["diff"]-(expected["updated"]["changed"]["auc"]-expected["recalibrated"]["changed"]["auc"]))<1.e-8
    save(OUT/"intervals.json",out)
    print(out["vs_base"])
if __name__=="__main__":main()
