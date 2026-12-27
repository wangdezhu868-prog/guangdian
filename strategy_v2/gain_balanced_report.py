"""Read only the new balanced assignments. Recompute scoring before aggregating."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"gain"
DIR=OUT/"balanced"

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def read(file):
    return json.loads(file.read_text("utf8"))

def parse(tag,spec):
    folder=DIR/tag
    meta=read(folder/"manifest.json")
    d=read(folder/"games.json")
    assert d["manifest"]==digest(folder/"manifest.json")
    assert meta["plan"]==digest(DIR/"plan.json")
    for k,h in meta["sha256"].items():assert digest(ROOT.parent/k)==h,k
    assert (meta["first_seed"],meta["dr"])==tuple(spec["domains"][tag])
    goldpath=OUT/(tag+"_gold")
    gold=read(goldpath/"ppo.json")
    assert digest(goldpath/"ppo.json")==meta["gold"]
    opponents=spec["rivals"]
    assert meta["pairs"]==[["read",o] for o in opponents]*2
    n=spec["n"]
    assert n==meta["layouts"]
    shape=(2,len(opponents),n,2)
    profiles=np.array(d["assignment"]).reshape(shape)
    assert np.array_equal(spec["assignments"][tag],profiles[0])
    assert (profiles.sum(0)==1).all() and (profiles.sum(3)==1).all() and (profiles.sum(2)==n//2).all()
    side=np.array(d["side"]).reshape(shape)
    assert (side==np.arange(2)).all()
    score=np.array(d["score"]).reshape(*shape,2)
    diff=score[...,0]-score[...,1]
    reg=np.array(d["regular"]).reshape(shape)
    p=np.array(d["points"]).reshape(shape)
    ok=p>=0
    assert np.isin(p,[-1.,0.,.5,1.]).all()
    assert (reg[ok]==np.where(diff==0,-1,np.where(diff>0,side,1-side))[ok]).all()
    assert not (ok&(reg<0)&~np.array(gold["valid"],bool).reshape(shape[1:])).any()
    result=np.where(reg<0,np.array(gold["winner"]).reshape(shape[1:]),reg)
    assert (p[ok]==np.where(result<0,.5,(result==side).astype(float))[ok]).all()
    risk=(np.array(d["risk"]).reshape(*shape,3)>0).any(-1)
    keep=np.repeat(ok.all(0).all(-1,keepdims=True),2,-1)
    assert keep.any()
    def reordered(a):
        return np.take_along_axis(a,profiles.argsort(axis=0),axis=0)
    wins,regwins,extra,risk,draw,points=map(reordered,(p==1,reg==side,reg<0,risk,p==.5,p))
    w=wins.astype(int)
    delta=(w[1]-w[0])*keep
    a=[keep,delta,(delta>0),(delta<0),*(v[i]*keep for v in (wins,regwins,extra,risk,draw,points) for i in range(2))]
    total=np.stack(a,-1).astype(float)
    summary=dict(source=digest(folder/"games.json"),valid=int(ok.sum()),total=int(ok.size),
                 delta_by_rival=dict(zip(opponents,delta.sum((1,2)).tolist())),delta_by_side=delta.sum((0,1)).tolist(),
                 delta_by_gain_slot=[int(delta[profiles[j]==1].sum()) for j in (0,1)])
    return total.sum((0,2)),summary

def report(blocks,rng):
    z=np.sum([b.sum(0) for b in blocks],0)
    draws=sum(b[rng.integers(len(b),size=(16384,len(b)))].sum(1) for b in blocks)
    return dict(n=int(z[0]),net=int(z[1]),better=int(z[2]),worse=int(z[3]),pp=100*z[1]/z[0],
                ci=np.percentile(100*draws[:,1]/draws[:,0],[2.5,97.5]).tolist(),
                **{name:z[4+2*i:6+2*i].tolist() for i,name in enumerate(("wins","regular_wins","golden","risk","draws","points"))})

def main():
    spec=read(DIR/"plan.json")
    assert digest(ROOT/"gain_balance.py")==spec["source"]
    assert digest(OUT/"plan.json")==spec["model_plan"]
    for k,h in read(OUT/"plan.json")["files"].items():assert digest(ROOT/k)==h,k
    rng=np.random.default_rng(851621)
    records=dict(arms=spec["arms"],criterion=spec["criterion"],plan=digest(DIR/"plan.json"))
    blocks=[]
    for tag in spec["domains"]:
        b,a=parse(tag,spec)
        blocks.append(b)
        records[tag]={**a,**report([b],rng)}
    records["combined"]=report(blocks,rng)
    (DIR/"audit.json").write_text(json.dumps(records,indent=2,allow_nan=False),"utf8")
    print(records["combined"])

if __name__=="__main__":main()
