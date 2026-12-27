"""Independent CPU reconstruction of the response-gated endgame experiment."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from strategy_v2.end_report import OUT,ROOT,digest,read
from strategy_v2.end_audit import boot

PLAN=OUT/"release_plan.json"

def provenance():
    spec=read(PLAN)
    for key in ("files","sim"):
        for k,h in spec[key].items():assert digest(ROOT/k)==h,k
    previous=OUT/"release_plan_v1.json"
    if previous.exists():
        raw=(OUT/"release_v1.py.txt").read_bytes()
        v1=read(previous)
        assert sha256(raw).hexdigest()==v1["files"]["end_release.py"]
        corrected=raw.replace(b"self.fresh=",b"self.gate_fresh=").replace(b"fresh=g.fresh,",b"fresh=g.gate_fresh,")
        v2=read(OUT/"release_plan_v2.json")
        assert corrected==(OUT/"release_v2.py.txt").read_bytes()
        v1["files"]["end_release.py"]=sha256(corrected).hexdigest()
        assert v1==v2
        current=corrected.replace(b"from strategy_v2.end_trigger import need_release",
            b"from strategy_v2.opening_trial import tensors\nfrom strategy_v2.end_trigger import need_release")
        assert current==(ROOT/"end_release.py").read_bytes()
        v2["files"]["end_release.py"]=sha256(current).hexdigest()
        assert v2==spec
    assert digest(OUT/"audit.json")==spec["discovery"]
    return spec

def domain(tag,spec):
    seed,dr,n=spec["sets"][tag]
    count=2*n*len(spec["opponents"])
    path=OUT/tag
    meta=read(path/"games.json")
    assert meta["plan"]==digest(PLAN) and meta["sha"]==digest(path/"events.npz")
    assert meta["first_seed"]==seed and meta["dr"]==dr and meta["layouts"]==n
    assert meta["pairs"]==[["read",r] for r in spec["opponents"]]
    for k,h in meta["sha256"].items():assert digest(ROOT.parent/k)==h
    order=np.array(meta["allocation"])
    assert np.array_equal(order,np.argsort(np.random.default_rng(seed+319).random((4,count)),axis=0))
    rev=np.argsort(order,axis=0)
    def gather(x):return x[rev,np.arange(count)]
    def get(k):return gather(np.array([v[k] for v in meta["records"]]))
    side=np.arange(count)%2
    scores=get("score")
    margin=scores@[1,-1]
    reg=np.where(margin==0,-1,np.where(margin>0,side,1-side))
    points=get("points")
    ok=points>=0
    assert np.isin(points,[-1.,0.,.5,1.]).all()
    assert (reg[ok]==get("regular")[ok]).all() and (get("health")[ok]==0).all()
    p=OUT/(tag+"_gold")/"ppo.json"
    assert digest(p)==meta["gold"]
    gold=read(p)
    assert not (ok&(reg<0)&~np.array(gold["valid"],bool)).any()
    final=np.where(reg<0,np.array(gold["winner"]),reg)
    assert (points[ok]==np.where(final<0,.5,final==side)[ok]).all()
    with np.load(path/"events.npz",allow_pickle=False) as obj:d=dict(obj)
    for k in ("x","stage","fresh","start","lead","eligible","command"):
        assert (d[k]==d[k][:1]).all(),k
    x=d["x"][0]
    h=x[:,224:256]
    assert np.array_equal(x[:,408:418].argmax(1),d["stage"][0])
    assert np.allclose(h[:,12]-h[:,13],d["lead"][0],atol=2e-6)
    eligible=(d["stage"][0]==8)&(d["lead"][0]<-.14)&d["fresh"][0]
    assert np.array_equal(eligible,d["eligible"][0])
    assert np.array_equal(d["chosen"],np.where(eligible[None]&(order!=3),order,0))
    choice=gather(d["option"])
    assert (choice[[0,3]]==-1).all() and (choice[:,~eligible]==-1).all()
    assert (choice[2,eligible]==1).all() and np.isin(choice[1,eligible],[1,2,3]).all()
    # Feedback and execution labels. These measurements never enter the release predicate.
    cmd=gather(d["motion"])
    cx,cy=cmd[...,0],cmd[...,1]
    direction=np.where(cx**2+cy**2<.01,0,np.where(abs(cx)>abs(cy),np.where(cx>0,1,2),np.where(cy<0,3,4)))
    after=gather(d["after"])
    original=d["start"][0]
    stage=gather(d["sequence"])
    timeline=after[:,:,:,2]-after[:,:,:,3]
    data=dict(score=margin,points=points,valid=ok,win=points==1,reg=reg==side,gold=reg<0,
              risk=get("risk").any(-1),option=choice,dir=direction,hit=(stage==4).any(2),cash=(stage==6).any(2),
              eligible=eligible,board=seed+np.arange(count)//2%n,lead=d["lead"][0],
              real=original[:,2]-original[:,3],side=side,role=np.arange(count)//(2*n))
    for j,k in enumerate((3,6,9,13.5,18)):data["t"+str(k)]=timeline[:,:,j]
    info=dict(source=digest(path/"games.json"),start=meta["initial"],raw=points.size,
              valid=int(ok.sum()),gold_valid=int(sum(gold["valid"])),seconds=meta["seconds"])
    return data,info

def group(z,mask,labels):
    ok=z["valid"]
    keep=mask&ok.all(0)
    m=int(keep.sum())
    if not m:return dict(n=0,eligible=int(mask.sum()))
    result=dict(n=m,eligible=int(mask.sum()),records={},effect={})
    keys=("win","reg","gold","risk","hit","cash")
    for i,name in enumerate(labels):
        result["records"][name]={k:int(z[k][i,keep].sum()) for k in keys}
    metrics=("win","reg","gold","risk","t3","t6","t9","t13.5","t18","score")
    cols=[keep,mask]
    desc=[]
    for k in metrics:
        a,b,c,d=z[k].astype(float)
        avg=(a+d)/2
        for target,v in (("probe",b-avg),("direct",c-avg),("probe_direct",b-c),("repeat",d-a)):
            cols.append(v*keep)
            desc.append((target+"_"+k,100. if k in keys else 1.))
    a,b,c,d=z["win"].astype(float)
    delta=b-(a+d)/2
    cols.extend([(delta-(~ok[0])*.5-(~ok[3])*.5)*mask,(delta+(~ok[1]))*mask])
    ar=np.stack(cols,axis=1)
    totals=ar.sum(0)
    reps=boot(z["board"],ar)
    for j,(k,s) in enumerate(desc,2):
        result["effect"][k]=dict(net=totals[j],mean=s*totals[j]/m,
            ci=np.percentile(s*reps[:,j]/np.maximum(reps[:,0],1),[2.5,97.5]).tolist())
    result["worst_bounds_pp"]=(100*totals[-2:]/totals[1]).tolist()
    result["worst_ci_pp"]=np.percentile(100*reps[:,-2]/np.maximum(reps[:,1],1),[2.5,97.5]).tolist()
    result["direction_diff_vs_read"]=[int((arr[keep]!=z["dir"][0,keep]).sum()) for arr in z["dir"]]
    result["duplicate_changed"]=int((z["points"][0,keep]!=z["points"][3,keep]).sum())
    result["actual_status_at_start"]=[int((np.sign(z["real"][keep])==j).sum()) for j in [-1,0,1]]
    return result

def metrics(z,spec):
    labels=spec["arms"]
    e=z["eligible"]
    out=dict(primary=group(z,e,labels),negative=group(z,~e,labels),all=group(z,np.ones_like(e),labels))
    out["by_probe"]={}
    for j,key in enumerate(("raid","draw","recall"),1):
        mask=e&(z["option"][1]==j)&z["valid"].all(0)
        out["by_probe"][key]=dict(n=int(mask.sum()),wins=z["win"][:,mask].sum(1).astype(int).tolist(),
             risk=z["risk"][:,mask].sum(1).astype(int).tolist())
    out["by_opponent"]={k:dict(n=int((e&(z["role"]==j)&z["valid"].all(0)).sum()),
                 wins=z["win"][:,e&(z["role"]==j)&z["valid"].all(0)].sum(1).astype(int).tolist())
                 for j,k in enumerate(spec["opponents"])}
    return out

def main():
    s=provenance()
    result=dict(plan=digest(PLAN),primary=s["primary"],labels=s["arms"],cpu=digest(Path(__file__)))
    data=[]
    for tag in s["sets"]:
        z,info=domain(tag,s)
        data.append(z)
        result[tag]=dict(**info,**metrics(z,s))
        print(tag,result[tag]["primary"]["n"],result[tag]["primary"]["effect"]["probe_win"])
    z={k:np.concatenate([a[k] for a in data],axis=-1) for k in data[0]}
    result["both"]=metrics(z,s)
    print("combined",result["both"]["primary"]["records"],result["both"]["primary"]["effect"]["probe_win"])
    (OUT/"release.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
if __name__=="__main__":main()
