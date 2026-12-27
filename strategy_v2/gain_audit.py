"""Independent CPU recomputation plus explicitly secondary repeated-control analysis."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"gain"


def read(path):
    return json.loads((OUT/path).read_text(encoding="utf8"))


def hashfile(p):
    return sha256(p.read_bytes()).hexdigest()


def group(tag,report,plan):
    seed,n,dr=plan["settings"][tag]
    names=plan["arms"]
    assert names==["read","gain","strike","repeat"]
    manifest=read(tag+"/manifest.json")
    assert manifest["plan"]==hashfile(OUT/"plan.json")
    assert (manifest["first_seed"],manifest["layouts"],manifest["dr"])==(seed,n,dr)
    assert manifest["pairs"]==[[arm,o] for arm in names for o in plan["opponents"]]
    for k,v in manifest["sha256"].items():assert hashfile(ROOT.parent/k)==v
    assert report["sources"][tag]==hashfile(OUT/tag/"games.json")
    raw=read(tag+"/games.json")
    assert manifest["gold"]==hashfile(OUT/(tag+"_gold")/"ppo.json")
    gold=read(tag+"_gold/ppo.json")
    p=np.array(raw["points"]).reshape(4,-1)
    assert np.isin(p,[-1.,0.,.5,1.]).all()
    score=np.array(raw["score"]).reshape(4,-1,2)
    margin=score[...,0]-score[...,1]
    reg=np.array(raw["regular"]).reshape(4,-1)
    side=np.arange(len(p[0]))%2
    expected=np.where(margin==0,-1,np.where(margin>0,side,1-side))
    assert np.array_equal(reg[p>=0],expected[p>=0])
    assert not ((reg<0)&(p>=0)&~np.array(gold["valid"],bool)).any()
    result=np.where(reg<0,np.array(gold["winner"]),reg)
    truth=np.where(result<0,.5,(result==side).astype(float))
    assert np.array_equal(p[p>=0],truth[p>=0])
    keep=(p>=0).all(0).reshape(-1,2).all(1).repeat(2)
    assert keep.sum()>0
    for i,k in enumerate(names[1:],1):
        test=report[tag]["paired"][k]["wins_only"]
        mask=((p[0]>=0)&(p[i]>=0)).reshape(-1,2).all(1).repeat(2)
        z=(p[i,mask]==1).astype(int)-(p[0,mask]==1)
        assert (test["n"],test["gain"],test["better"],test["worse"])==(mask.sum(),z.sum(),(z>0).sum(),(z<0).sum())
    risk=np.array(raw["risk"]).reshape(4,-1,3)
    mem=np.array(raw["memory"]).reshape(4,-1,12)
    assert not mem[[0,3]][:,:,[1,3,4]].any()
    return dict(win=p==1,results=p,reg=reg,n=n,ok=keep,risk=(risk>0).any(2),side=side)


def aggregate(data):
    rng=np.random.default_rng(786)
    draws=np.zeros((8192,5))
    rows=[]
    for d in data:
        w=d["win"].astype(float)
        read,gain,strike,repeat=w
        avg=(read+repeat)*.5
        k=d["ok"]
        n=d["n"]
        x=np.stack([gain-repeat,gain-avg,strike-avg,repeat-read,np.ones_like(avg)],1)*k[:,None]
        blocks=x.reshape(-1,n,2,5).sum((0,2))
        draws+=blocks[rng.integers(n,size=(len(draws),n))].sum(1)
        rows.append(x.sum(0))
    total=np.sum(rows,0)
    keep=np.concatenate([d["ok"] for d in data])
    def join(key):return np.concatenate([d[key] for d in data],1)[:,keep]
    win,p,g,risk=map(join,("win","results","reg","risk"))
    side=np.concatenate([d["side"] for d in data])[keep]
    result=dict(n=int(keep.sum()),names=["read","gain","strike","repeat"],
                wins=win.sum(1).tolist(),regular_wins=(g==side).sum(1).tolist(),
                golden=(g<0).sum(1).tolist(),risk=risk.sum(1).tolist(),
                control_disagreements=int((p[0]!=p[3]).sum()),
                control_regular_disagreements=int((g[0]!=g[3]).sum()))
    for i,key in enumerate(["gain_repeat","gain_mean","strike_mean","repeat_read"]):
        result[key]=dict(net=total[i],pp=100*total[i]/total[4],
                         ci=np.percentile(100*draws[:,i]/draws[:,4],[2.5,97.5]).tolist())
    return result


def main():
    plan=read("plan.json")
    for k,v in plan["files"].items():assert hashfile(ROOT/k)==v,k
    report=read("report.json")
    domains={k:group(k,report,plan) for k in ("standard","dr")}
    out={k:aggregate([v]) for k,v in domains.items()}
    out["combined"]=aggregate(list(domains.values()))
    out["scope"]="Post hoc shared four-arm pairs. Resample layouts within domain. No extra trial counted."
    (OUT/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    print(out["combined"])


if __name__=="__main__":
    main()
