"""Summarize paired gold trials with a common denominator and layout-clustered uncertainty."""
import argparse
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).parent/"results"/"g3"/"test"


def unpack(data,shape):
    w=np.asarray(data["winner"]).reshape(shape)
    v=np.asarray(data["valid"],bool).reshape(shape)
    if shape[-1]!=2 or not np.isin(w,[-1,0,1]).all():
        raise ValueError("Winner or color coding")
    # Select only complete paired games across all arms and both candidate colors.
    keep=v.all(axis=(0,-1))
    p=np.where(w<0,.5,(w==np.arange(2)).astype(float))
    foul=np.asarray(data["risk"]).reshape((*shape,3))
    event=np.asarray(data["gold_time"]).reshape(shape)
    return keep,p,foul,event


def compare(p,base,candidate,keep):
    """Input [domain,opponent,layout,color], same opponent-color group in both arms."""
    diff=np.where(keep[...,None],candidate-base,0.)
    rng=np.random.default_rng(7291)
    draws=np.zeros((8192,2))
    for k,d in zip(keep,diff):
        l=k.shape[1]
        rows=np.stack((d.sum((0,2)),2*k.sum(0)),axis=1)
        idx=rng.integers(0,l,(8192,l))
        draws+=rows[idx].sum(1)
    if not keep.any():
        raise ValueError("No complete pairs")
    draws=draws[draws[:,1]>0]
    return dict(metric=p,n=int(2*keep.sum()),better=int((diff>0).sum()),worse=int((diff<0).sum()),
                gain=float(diff.sum()),delta_pp=round(float(50*diff.sum()/keep.sum()),2),
                ci_pp=np.percentile(100*draws[:,0]/draws[:,1],[2.5,97.5]).round(2).tolist())


def report(root=OUT):
    def load(key):
        return json.loads((root/(key+".json")).read_text("utf8"))
    m=load("manifest")
    arms=m["arms"]
    shape=(len(arms),len(m["sensors"]),len(m["opponents"]),m["layouts"],2)
    rows=[unpack(load(tag),shape) for tag in ("standard","dr")]
    out=dict(arms=arms,sensors={},nworld=2*int(np.prod(shape)))
    for i,key in enumerate(m["sensors"]):
        keep=np.stack([a[i] for a,_,_,_ in rows])
        points,fouls,times=[np.stack([x[j][:,i] for x in rows],axis=1) for j in (1,2,3)]
        ds=out["sensors"][key]={}
        for name,domain in (("standard",slice(0,1)),("dr",slice(1,2)),("pooled",slice(None))):
            k=keep[domain]
            r=ds[name]=dict(valid_common=2*int(k.sum()),arms={},comparisons={})
            for u,arm in enumerate(arms):
                p=points[u,domain][k]
                risks=fouls[u,domain][k]
                t=times[u,domain][k]
                win=p==1.
                r["arms"][arm]=dict(wins=int(win.sum()),losses=int((p==0.).sum()),
                    pending=int((p==.5).sum()),win_pct=round(100*float(win.mean()),2),
                    points_pct=round(100*float(p.mean()),2),
                    risky_games=int((risks>0).any(-1).sum()),risk=risks.sum((0,1)).tolist(),
                    median_time_if_win=round(float(np.median(t[win])),3) if win.any() else None)
            for b,ref in enumerate(arms[:-1]):
                a,c=points[b,domain],points[-1,domain]
                r["comparisons"][ref]=dict(points=compare("points",a,c,k),
                    wins=compare("wins",(a==1.).astype(float),(c==1.).astype(float),k))
            if name=="pooled":
                r["by_opponent"]={}
                for j,opp in enumerate(m["opponents"]):
                    r["by_opponent"][opp]=compare("points",points[0,:,j:j+1],points[-1,:,j:j+1],
                                                   keep[:,j:j+1])
            print(key,name,[(arm,q["wins"],q["losses"],q["pending"],q["points_pct"])
                            for arm,q in r["arms"].items()],r["comparisons"][arms[0]]["points"])
    dest=root/"summary.json"
    dest.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=OUT)
    report(**vars(parser.parse_args()))
