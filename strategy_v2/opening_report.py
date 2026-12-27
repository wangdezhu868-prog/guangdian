"""Recompute each gold tiebreak, stage, duration, allocation and outcome on CPU."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"opening"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()

def domain(tag,spec):
    seed,dr=spec["domains"][tag]
    n=spec["n"]
    rivals=spec["rivals"]
    d=OUT/tag
    screen=read(d/"screen.json")
    trial=read(d/"run.json")
    assert screen["plan"]==trial["plan"]==digest(OUT/"plan.json")
    assert screen["initial"]==digest(d/"initial.pt") and trial["screen"]==digest(d/"screen.json")
    assert screen["pairs"]==[["read",op] for op in rivals]
    for m in (screen,trial):
        assert m["first_seed"]==seed and m["dr"]==dr and m["requested"]==n
        for f,h in m["sha256"].items():assert digest(ROOT.parent/f)==h
    eligible=np.array(screen["proposal"])==1
    assert np.array_equal(screen["proposal"],screen["executed"])
    assert len(eligible)==len(rivals)*2*n
    ix=np.asarray(trial["scenario"])
    keep=np.repeat(eligible.reshape(-1,2).any(1),2)
    np.testing.assert_array_equal(ix,np.flatnonzero(keep))
    assert trial["pairs"]==[["read",rivals[j//(2*n)]] for j in ix[::2]]*4
    assign=np.array(trial["assignment"])
    model=np.random.default_rng(seed+515)
    assert np.array_equal(assign,np.stack([model.permutation(4) for _ in ix],1))
    order=assign.argsort(0)
    def group(values):
        return np.take_along_axis(np.asarray(values).reshape(assign.shape),order,axis=0)
    proposal=group(trial["proposal"])
    mode=group(trial["executed"])
    started=proposal==1
    assert (mode[~started]==proposal[~started]).all()
    assert (mode[[0,2]]==proposal[[0,2]]).all()
    assert np.isin(mode[1,started[1]],[0,8]).all()
    assert (mode[3,started[3]]==5).all()
    score=(np.array(trial["score"])@[1,-1]).reshape(4,-1)
    side=np.broadcast_to(ix%2,score.shape)
    assert np.array_equal(side,np.array(trial["side"]).reshape(4,-1))
    p=np.array(trial["points"]).reshape(4,-1)
    assert np.isin(p,[-1.,0.,.5,1.]).all()
    valid=p>=0
    reg=np.where(score==0,-1,np.where(score>0,side,1-side))
    assert (reg[valid]==np.array(trial["regular"]).reshape(4,-1)[valid]).all()
    path=OUT/(tag+"_gold")/"ppo.json"
    assert trial["gold"]==digest(path)
    g=read(path)
    assert not (valid&(reg<0)&~np.asarray(g["valid"],bool)[ix]).any()
    final=np.where(reg<0,np.array(g["winner"])[ix],reg)
    assert np.array_equal(p[valid],np.where(final<0,.5,final==side)[valid])
    win=group(p==1).astype(float)
    regs=group(reg==side)
    gold=group(reg<0)
    alert=group(np.array(trial["risk"]).any(1))
    margin=group(np.array(trial["margin48"])@[1,-1])
    val=group(valid)
    target=eligible[ix]
    primary=target&val.all(0)
    idx=ix//2%n
    rank=ix//(2*n)
    records={}
    for k,name in enumerate(spec["policies"]):
        records[name]=[int(x[k,primary].sum()) for x in (win,regs,gold,alert,started,margin)]
    # Worst case imputes only truly missing wins. Known results are retained.
    lower=win[1]-.5*(win[0]+win[2]+1.-val[0]+1.-val[2])
    upper=win[1]+1.-val[1]-.5*(win[0]+win[2])
    columns=[primary,target,lower*target,upper*target]
    for arr in (win,margin,regs.astype(float),alert.astype(float)):
        avg=(arr[0]+arr[2])*.5
        columns.extend([(arr[1]-avg)*primary,(arr[3]-avg)*primary,(arr[2]-arr[0])*primary,
                        (arr[1]-arr[0])*primary,(arr[1]-arr[2])*primary])
    blocks=np.zeros((n,len(columns)))
    np.add.at(blocks,idx,np.stack(columns,1))
    summary=dict(source=digest(d/"run.json"),n=int(primary.sum()),screened=len(eligible),
                 selected=int(eligible.sum()),raw=p.size,valid=int(valid.sum()),gold_ran=len(g["winner"]),
                 gold_valid=int(np.sum(g["valid"])),boards_with_cases=len(np.unique(idx[primary])),
                 records=records,read_repeat_different=int((group(p)[0,primary]!=group(p)[2,primary]).sum()),
                 excluded=int(target.sum()-primary.sum()),
                 n_by_rival=np.bincount(rank[primary],minlength=len(rivals)).tolist())
    return summary,blocks

def summarize(datasets,rng):
    blocks=[b for _,b in datasets]
    z=sum(b.sum(0) for b in blocks)
    assert z[0]>0
    draws=sum(a[rng.integers(len(a),size=(16384,len(a)))].sum(1) for a in blocks)
    records={k:sum(np.array(s["records"][k]) for s,_ in datasets).tolist() for k in datasets[0][0]["records"]}
    out=dict(n=int(z[0]),selected=int(z[1]),records=records,missing_bound_pp=(100*z[2:4]/z[1]).tolist(),
             worst_ci=np.percentile(100*draws[:,2]/draws[:,1],[2.5,97.5]).tolist())
    for j,name in enumerate(("win_pp","margin_4_8","regulation_pp","risk_pp")):
        scale=1 if j==1 else 100
        row={}
        for k,label in enumerate(("wait_avg","direct_avg","repeat_read","wait_read","wait_repeat")):
            i=4+5*j+k
            row[label]=dict(net=z[i],mean=scale*z[i]/z[0],ci=np.percentile(scale*draws[:,i]/draws[:,0],[2.5,97.5]).tolist())
        out[name]=row
    return out

def main():
    spec=read(OUT/"plan.json")
    from strategy_v2.opening_revision import verify
    verify(OUT/"plan.json",dict(spec,source=digest(ROOT/"opening_trial.py")))
    d={k:domain(k,spec) for k in spec["domains"]}
    rng=np.random.default_rng(902991)
    output=dict(plan=digest(OUT/"plan.json"),scope=spec["primary"],
                columns=["final_wins","regular_wins","golden","alerts","called_draw","margin48_sum"],
                combined=summarize(list(d.values()),rng))
    for key,value in d.items():output[key]={**value[0],**summarize([value],rng)}
    (OUT/"audit.json").write_text(json.dumps(output,indent=2,allow_nan=False),"utf8")
    print(output["combined"]["records"],output["combined"]["win_pp"])

if __name__=="__main__":main()
