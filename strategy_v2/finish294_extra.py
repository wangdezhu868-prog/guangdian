"""Read-only recomputation for fresh rematches on already completed regular games."""
import numpy as np
from strategy_v2.finish294_fresh import OLD,HERE,PLAN,SETS,protocol,sha,read,json
from strategy_v2.finish294_recheck import domain,comparison
def run():
    assert read(PLAN)==protocol()
    with np.load(OLD/"evidence.npz") as f:old=dict(f)
    orig=read(OLD/"summary.json")
    groups=[];ids=[];detail={}
    for tag,(seed,noise,n) in SETS.items():
        raw=[]
        for rep in ("first","again"):
            path=HERE/rep/tag/"gold.npz"
            meta=read(path.with_suffix(".json"))
            assert sha(path)==meta["data_sha"] and meta["sha"]==sha(OLD/"seal.json")
            assert meta["seed"]==seed+800000 and meta["engine"]==read(OLD/tag/"gold.json")["engine"]
            with np.load(path) as f:z=dict(f)
            assert z["valid"].all() and not z["health"].any() and np.isin(z["winner"],[-1,0,1]).all()
            assert (z["peaks"][:2]<[192*16*n,768]).all() and not int(z["peaks"][2])&~1536
            assert (z["foul_counts"]>=0).all()
            a=np.arange(n*16)
            np.testing.assert_array_equal(z["board"],seed+800000+(a//2)%n)
            assert not np.intersect1d(z["board"],old[tag+"_g_board"]).size
            raw.append(z)
        for k in raw[0]:np.testing.assert_array_equal(raw[0][k],raw[1][k])
        d=domain(old,tag,orig["proof"][tag])
        i=np.flatnonzero(d["external"]&d["valid"].all(1))
        ids.append(d["board"][i])
        role=i//48;side=i%2
        v=d["reg_win"][i,:3];draw=d["reg_tie"][i,:3]
        warn=d["reg_alert"][i,:3]
        cases=[]
        for j in range(n):
            u=role*(2*n)+((i//2%24+j)%n)*2+side
            w=v|(draw&(z["winner"][u]==side)[:,None])
            f=warn|(draw&(z["foul_counts"][u,side].sum(1)>0)[:,None])
            cases.append(np.stack((w,f),-1))
        groups.append(np.stack(cases))
        detail[tag]=dict(raw=len(z["winner"]),valid=len(i),boards=n,peak=z["peaks"].tolist(),gold_wins=int((z["winner"]==a%2).sum()))
    w=np.concatenate(groups,1)
    assert w.shape==(48,764,3,2)
    result={}
    for name,v in (("first",w[0]),("second",w[24]),("two",w[[0,24]].mean(0)),("pool",w.mean(0))):
        counts=v.sum(0)
        out=dict(wins=counts[:,0].tolist(),alerts=counts[:,1].tolist())
        for j,key in ((1,"cart36"),(2,"blind36")):
            effects=comparison(ids,v[:,j,0].astype(float)-v[:,0,0])
            out[key]={k:effects[k] for k in ("gain","ci975")}
        result[name]=out
    return dict(plan=sha(PLAN),description="Same regular outcomes. Fresh gold only. Pooled CIs conditional on realised gold pool. Candidate order whole, cart36, blind36.",proof=detail,results=result)
if __name__=="__main__":
    r=run()
    path=HERE/"summary.json"
    if not path.exists():path.write_text(json.dumps(r,indent=2),encoding="utf8")
    else:assert read(path)==r
    print(r)
