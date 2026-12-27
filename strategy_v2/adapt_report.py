"""Independent CPU accounting. Never train on this report."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"adapt"
PLAN=OUT/"plan.json"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()

def trials(tag,spec):
    folder=OUT/tag
    raw=read(folder/"games.json")
    meta=read(folder/"manifest.json")
    seed,n,dr=spec["settings"][tag]
    assert meta["plan"]==digest(PLAN) and raw["manifest"]==digest(folder/"manifest.json")
    assert digest(folder/"probe.npy")==raw["probes"]
    for k,v in meta["sha256"].items():assert digest(ROOT.parent/k)==v,k
    assert [meta["first_seed"],meta["layouts"],meta["dr"]]==[seed,n,dr]
    p=np.asarray(raw["points"])
    assert np.isin(p,[-1,0,.5,1]).all()
    side=np.arange(len(p))%2
    assert np.array_equal(side,raw["side"])
    diff=np.array(raw["score"])@[1,-1]
    reg=np.where(diff==0,-1,np.where(diff>0,side,1-side))
    good=p>=0
    assert (reg[good]==np.array(raw["regular"])[good]).all()
    audit=dict(valid=int(good.sum()),ran=len(p),source=digest(folder/"games.json"))
    assignment=np.array(raw["assignment"])
    log=np.array(raw["log"])
    assert np.array_equal(log[:,0],log[:,1]+log[:,2])
    assert not log[assignment==0,1].any() and not log[assignment==3,2].any()
    if tag=="league":
        assert np.array_equal(p[good],np.where(reg<0,.5,reg==side)[good])
        pairs=meta["pairs"]
        a,b=assignment.reshape(2,len(pairs),2*n)
        for j,(left,right) in enumerate(pairs):
            assert (a[j]==spec["plans"].index(left)).all() and (b[j]==spec["plans"].index(right)).all()
            x=p.reshape(-1,n,2)[j]
            v=x[(x>=0).all(1)]
            audit[left+"-"+right]=dict(n=v.size,w=int((v==1).sum()),l=int((v==0).sum()),draw=int((v==.5).sum()))
        return audit
    roles=spec["rivals"]
    assert meta["pairs"]==[["assigned",o] for o in roles]*4
    goldpath=OUT/(tag+"_gold")/"ppo.json"
    assert digest(goldpath)==meta["gold"]
    g=read(goldpath)
    gold=np.tile(g["winner"],4)
    gv=np.tile(g["valid"],4)
    assert not (good&(reg<0)&~gv.astype(bool)).any()
    final=np.where(reg<0,gold,reg)
    assert np.array_equal(p[good],np.where(final<0,.5,final==side)[good])
    shape=(4,len(roles),n,2)
    arm=assignment.reshape(shape)
    assert np.array_equal(arm,spec["allocation"][tag])
    assert (np.sort(arm,axis=0)==np.arange(4)[:,None,None,None]).all()
    assert (arm[:,:,:,0]!=arm[:,:,:,1]).all()
    order=arm.argsort(axis=0)
    def sort(x):return np.take_along_axis(x.reshape(shape),order,axis=0)
    keep=sort(good).all(0).all(-1,keepdims=True).repeat(2,-1)
    risk=np.array(raw["risk"]).any(1)
    z=np.stack([sort(t) for t in (p==1,reg==side,reg<0,risk,p==.5,p)],-1)
    w=z[...,0]
    slots=np.stack([keep,*[(x*keep) for group in np.moveaxis(z,-1,0) for x in group],
                    *[(x*keep) for i in range(4) for x in [sort(log[:,j])[i] for j in range(10)]]],-1)
    blocks=slots.sum((0,2))
    winrows={}
    for i,j in ((1,0),(2,0),(3,0),(1,3),(2,3)):
        key=spec["plans"][i]+"-"+spec["plans"][j]
        diff=(w[i]-w[j])*keep
        paired=sort(good)[[i,j]].all(0).all(-1,keepdims=True).repeat(2,-1)
        low=w[i]-w[j]-(~sort(good)[j])
        high=w[i]-w[j]+(~sort(good)[i])
        winrows[key]=dict(block=np.stack([diff,keep,diff>0,diff<0,low,high,np.ones_like(keep),
                           (w[i]-w[j])*paired,paired],-1).sum((0,2)),rivals=diff.sum((1,2)),colors=diff.sum((0,1)))
    prob=np.load(folder/"probe.npy",allow_pickle=False)[...,:8]
    assert np.isfinite(prob).all() and np.allclose(prob.sum(-1),1.,atol=1e-5)
    label=np.repeat(np.tile(np.arange(8),4),n*2)
    audit.update(golden_valid=int(np.sum(g["valid"])),golden_ran=len(g["valid"]),
                 probe_times=meta["probes"],observed_type_accuracy=(prob.argmax(-1)==label[:,None]).mean(0).tolist())
    return audit,blocks,winrows


def summarise(inputs,spec,rng):
    z=sum(v[1].sum(0) for v in inputs)
    n=int(z[0])
    totals=z[1:25].reshape(6,4)
    names=("wins","regulation","golden","alerts","draws","points")
    columns=("opportunities","read","gain","switches","last_expert_sum","overrides","draw","recall","turns","replanned")
    tactics=z[25:].reshape(4,10)
    out=dict(n=n,records={},comparisons={})
    for i,name in enumerate(spec["plans"]):
        out["records"][name]={**dict(zip(names,totals[:,i].tolist())),
                             "tactics":dict(zip(columns,tactics[i].tolist()))}
    for key in inputs[0][2]:
        groups=[v[2][key] for v in inputs]
        b=[x["block"] for x in groups]
        total=sum(x.sum(0) for x in b)
        draw=sum(x[rng.integers(len(x),size=(16384,len(x)))].sum(1) for x in b)
        def ci(i,j):return np.percentile(100*draw[:,i]/draw[:,j],[2.5,97.5]).tolist()
        out["comparisons"][key]=dict(net=int(total[0]),pp=100*total[0]/n,ci=ci(0,1),
             better=int(total[2]),worse=int(total[3]),worst_case_ci=ci(4,6),
             possible_net=total[4:6].tolist(),pair_only_n=int(total[8]),pair_only_pp=100*total[7]/total[8],
             by_rival=dict(zip(spec["rivals"],sum(g["rivals"] for g in groups).tolist())),
             by_side=sum(g["colors"] for g in groups).tolist())
    return out


def main():
    spec=read(PLAN)
    for k,h in spec["files"].items():assert digest(ROOT/k)==h,k
    rng=np.random.default_rng(88011)
    reports={name:trials(name,spec) for name in ("standard","dr")}
    out={"scope":spec["primary"],"plan":digest(PLAN),
         "league":trials("league",spec),"combined":summarise(list(reports.values()),spec,rng)}
    for name,row in reports.items():out[name]={**row[0],**summarise([row],spec,rng)}
    (OUT/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False),"utf8")
    for key,c in out["combined"]["comparisons"].items():print(key,c["net"],c["pp"],c["ci"])

if __name__=="__main__":main()
