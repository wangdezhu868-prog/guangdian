"""Validate matched starts, reconstruct winners and resample complete layout clusters."""
from pathlib import Path
import numpy as np
from strategy_v2.opening_report import ROOT,digest,read
import json
OUT=ROOT/"results"/"fork20"
KEYS=("win","reg","gold","alert","delta48","different","wait_only","read_only")

def check(tag,plan):
    n=plan["layouts"]
    rivals=plan["rivals"]
    m=n*len(rivals)*2
    seed,dr=plan["boards"][tag]
    p=OUT/(tag+".json")
    raw=read(p)
    assert raw["plan"]==digest(OUT/"plan.json")
    assert raw["first_seed"]==seed and raw["dr"]==dr and raw["layouts"]==n
    assert raw["pairs"]==[["read",r] for r in rivals]
    for k,h in raw["sha256"].items():assert digest(ROOT.parent/k)==h
    path=OUT/(tag+"_gold")/"ppo.json"
    assert raw["gold"]==digest(path)
    gold=read(path)
    a,b=raw["passes"]
    for k in ("inputs","rival","side","proposal","start"):assert a[k]==b[k],k
    assert len(a["inputs"])==len(a["rival"])==64
    side=np.arange(m)%2
    np.testing.assert_array_equal(side,a["side"])
    arm=np.array(raw["order"])
    rng=np.random.default_rng(seed+4321)
    order=np.stack([rng.permutation(np.arange(2*len(rivals))%2) for _ in range(n)])
    np.testing.assert_array_equal(arm.reshape(-1,n,2).transpose(1,0,2).reshape(n,-1),order)
    proposal=np.array(a["proposal"])
    action=proposal==1
    for i,pas in enumerate((a,b)):
        act=np.array(pas["executed"])
        wait=action&((arm^i)==1)
        assert (act[~wait]==proposal[~wait]).all() and np.isin(act[wait],[0,8]).all()
    def sort(key):
        x=np.array([a[key],b[key]])
        return x[[arm,arm^1],np.arange(m)]
    points=sort("points")
    assert np.isin(points,(-1.,0.,.5,1.)).all()
    valid=points>=0
    margin=sort("score")@[1,-1]
    regular=np.where(margin==0,-1,np.where(margin>0,side,1-side))
    assert (regular[valid]==sort("regular")[valid]).all()
    assert not (valid&(regular<0)&~np.array(gold["valid"],bool)).any()
    final=np.where(regular<0,np.array(gold["winner"]),regular)
    assert (points[valid]==np.where(final<0,.5,final==side)[valid]).all()
    health=sort("health")
    assert (health[valid]==0).all()
    values=dict(win=points==1,reg=regular==side,gold=regular<0,
        alert=sort("risk").any(2),delta48=sort("margin48")@[1,-1])
    meta=dict(sha256=digest(p),worlds=m,valid=int(valid.sum()),gold_valid=int(np.sum(gold["valid"])),
              input_hash=a["inputs"],opponent_first_command=a["rival"],seconds=raw["seconds"])
    blocks={}
    for key,mask in (("draw",action),("unchanged",~action)):
        counts=paired(mask,values,points)
        assert counts.shape==(m,15)
        blocks[key]=counts.reshape(len(rivals),n,2,-1).sum((0,2))
        meta[key+"_rivals"]=dict(zip(rivals,counts.reshape(len(rivals),n*2,-1)[:,:,0].sum(1).astype(int).tolist()))
    return meta,blocks

def paired(mask,values,points):
    valid=points>=0
    keep=mask&valid.all(0)
    win=values["win"].astype(float)
    lo=win[1]-win[0]-(~valid[0])
    hi=win[1]-win[0]+(~valid[1])
    cols=[keep,mask,lo*mask,hi*mask]
    for k in ("win","reg","gold","alert","delta48"):
        v=values[k].astype(float)
        cols.append((v[1]-v[0])*keep)
    cols.extend([keep&(points[0]!=points[1]),keep&(win[1]>win[0]),keep&(win[0]>win[1]),
                 keep*win[0],keep*win[1],keep*(points[0]==points[1])])
    return np.stack(cols,1)

def summarize(blocks,rng):
    z=sum(a.sum(0) for a in blocks)
    assert z[0]>0 and z[1]>=z[0] and z[0]==z[9]+z[14] and z[4]==z[10]-z[11]==z[13]-z[12]
    draws=sum(a[rng.integers(len(a),size=(16384,len(a)))].sum(1) for a in blocks)
    assert draws[:,0].min()>0
    summary=dict(n=int(z[0]),eligible=int(z[1]),read=int(z[12]),wait=int(z[13]),
         bounds_pp=(100*z[2:4]/z[1]).tolist(),worst_ci=np.percentile(100*draws[:,2]/draws[:,1],[2.5,97.5]).tolist())
    for j,k in enumerate(KEYS,4):
        scale=1 if k=="delta48" else 100
        summary[k]=dict(net=int(z[j]),mean=scale*z[j]/z[0],ci=np.percentile(scale*draws[:,j]/draws[:,0],[2.5,97.5]).tolist())
    return summary

def main():
    plan=read(OUT/"plan.json")
    for f,h in plan["sources"].items():assert digest(ROOT/f)==h
    data={k:check(k,plan) for k in plan["boards"]}
    rng=np.random.default_rng(778154)
    report=dict(plan=digest(OUT/"plan.json"),cpu=digest(Path(__file__)),primary=plan["primary"])
    for tag,items in [("combined",list(data.values())),*((k,[v]) for k,v in data.items())]:
        summary={key:summarize([b[key] for a,b in items],rng) for key in ("draw","unchanged")}
        report[tag]={**(items[0][0] if len(items)==1 else {}),**summary}
        print(tag,summary["draw"]["n"],summary["draw"]["win"],summary["unchanged"]["different"])
    (OUT/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")

if __name__=="__main__":main()
