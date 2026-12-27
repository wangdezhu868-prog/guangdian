"""Recompute on CPU all competing decisions, phase results and paired evidence."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from strategy_v2.end_report import OUT,ROOT,MODEL,digest,read,pick

def verify_onnx(data):
    # Check all input histories from both vehicles with the deployment runtime.
    from strategy_v2.end_live import Endpoint
    net=Endpoint(MODEL)
    diffs=[]
    for j in range(2):
        peak=0.;flips=0
        for p in range(4):
            for i,x in enumerate(data["raw"][p,j]):
                idx=(p,j,i)
                pred=data["prior"][idx]
                z=net.models[j].run(None,dict(x=x[None],prior=pred[None]))
                for name,q in zip(("win","adv","cmd","change","sd"),z):
                    peak=max(peak,float(np.abs(q[0]-data[name][idx]).max()))
                flips+=int(pick(z[1],net.cut)[0]!=data["offered"][idx])
        assert peak<.0001
        diffs.append(dict(max_difference=peak,option_mismatches=flips,rows=4*data["raw"].shape[2]))
    return diffs

def domain(tag,plan):
    path=OUT/tag
    raw=read(path/"games.json")
    seed,dr,n=plan["roots"][tag]
    assert raw["protocol"]==digest(OUT/"test.json") and not raw["smoke"]
    assert raw["first_seed"]==seed and raw["layouts"]==n and raw["dr"]==dr
    assert raw["selection"]==digest(OUT/"audit.json") and raw["fixed"]==read(OUT/"audit.json")["fixed"]
    assert raw["model"]==digest(MODEL/"fit.json") and raw["probe"]==digest(path/"probe.npz")
    assert raw["pairs"]==[["read",r] for r in ["buzzer","br3","ppo","raid","br2","shadow","mirror","defender"]*2+["br2"]*3]
    for k,h in raw["sha256"].items():assert digest(ROOT.parent/k)==h
    p=OUT/(tag+"_gold")/"ppo.json"
    assert raw["gold"]==digest(p)
    gold=read(p)
    m=38*n
    orig=16*n
    size=2*orig
    order=np.array(raw["order"])
    assert np.array_equal(order,np.argsort(np.random.default_rng(seed+4721).random((4,m)),0))
    with np.load(path/"probe.npz",allow_pickle=False) as block:probe=dict(block)
    act=probe["chosen"]
    assert act.shape==(4,2,m+6*n)
    assert (probe["raw"][:,0]==probe["raw"][:1,0]).all()
    assert (probe["raw"][:,0,:,418:421]==0).all()
    assert (probe["raw"][:,1,:,418:421]==np.eye(3)[act[:,0]]).all()
    assert np.array_equal(pick(probe["adv"],plan["train"]["cut"]),probe["offered"])
    arms=np.concatenate((order,np.broadcast_to(np.repeat(np.arange(3),n*2),(4,n*6))),1)
    expected=np.where(arms[:,None]==1,probe["offered"],
                      np.where(arms[:,None]==2,np.array(raw["fixed"])[None,:,None],0))
    assert np.array_equal(expected,act)
    assert np.all(probe["actual"][act==0]==-1)
    fresh=probe["raw"][:,:,:,224+6]>.5
    assert np.all(probe["actual"][~fresh]==-1)
    parity=verify_onnx(probe)
    rev=np.argsort(order,0)
    def gather(a):return a[rev,np.arange(m)]
    def get(k):return gather(np.array([r[k] for r in raw["records"]]))
    side=np.arange(m)%2
    points=get("points")
    valid=points>=0.
    assert np.isin(points,[-1.,0.,.5,1.]).all()
    assert (get("health")[valid]==0).all()
    margin=get("score")@[1,-1]
    regular=np.where(margin==0,-1,np.where(margin>0,side,1-side))
    assert (get("regular")[valid]==regular[valid]).all()
    g=np.array(gold["winner"]*2+[-1]*(6*n))
    gv=np.array(gold["valid"]*2+[True]*(6*n),bool)
    assert not (valid&(regular<0)&~gv).any()
    final=np.where(regular<0,g,regular)
    assert (points[valid]==np.where(final<0,.5,final==side)[valid]).all()
    a=gather(act[:,0,:m]);b=gather(act[:,1,:m])
    z=dict(win=points==1,points=points,reg=regular==side,gold=regular<0,risk=get("risk").any(-1),
           valid=valid,margin=margin,a=a,b=b)
    z.update(board=seed+np.arange(m)//2%n,role=np.arange(m)//(2*n))
    report=dict(sha=digest(path/"games.json"),n=m,valid=int(valid.sum()),gold=int(sum(gold["valid"])),
                onnx=parity,initial=raw["initial"],seconds=raw["seconds"])
    return report,z

def boot(board,arr):
    # All branches for one board resampled as a unit, with environments separate.
    rng=np.random.default_rng(108153)
    reps=0
    for dom in np.unique(board//10000):
        mask=board//10000==dom
        _,pos=np.unique(board[mask],return_inverse=True)
        s=np.zeros((pos.max()+1,arr.shape[1]))
        np.add.at(s,pos,arr[mask])
        reps+=s[rng.integers(len(s),size=(16384,len(s)))].sum(1)
    return reps

def summary(z,select):
    ok=z["valid"][:,select];mask=ok.all(0)
    n=int(mask.sum())
    assert n
    names=("read","model","fixed","repeat")
    net={}
    board=z["board"][select]
    summary=dict(total=len(mask),n=n,results={},options=[])
    inputs=[mask,np.ones(len(mask))]
    for i,name in enumerate(names):
        summary["results"][name]={k:int(z[k][i,select][mask].sum()) for k in ("win","reg","gold","risk")}
    for k in ("win","reg","risk","gold"):
        v=z[k][:,select].astype(float)
        base=.5*(v[0]+v[3])
        for l,diff in (("model_vs_avg",v[1]-base),("model_vs_fixed",v[1]-v[2]),
                       ("fixed_vs_avg",v[2]-base),("repeat_vs_read",v[3]-v[0])):
            net[k+"_"+l]=len(inputs)
            inputs.append(diff*mask)
    die=z["win"][:,select].astype(float)
    effect=die[1]-.5*(die[0]+die[3])
    inputs.extend([effect-.5*(~ok[0]).astype(float)-.5*(~ok[3]).astype(float),effect+(~ok[1]).astype(float)])
    ar=np.stack(inputs,axis=1)
    total=ar.sum(0)
    draws=boot(board,ar)
    summary["bounds_pp"]=(100*total[-2:]/total[1]).tolist()
    summary["worst_ci"]=np.percentile(100*draws[:,-2]/draws[:,1],[2.5,97.5]).tolist()
    for k,i in net.items():
        summary[k]=dict(net=total[i],pp=100*total[i]/n,ci=np.percentile(100*draws[:,i]/draws[:,0],[2.5,97.5]).tolist())
    summary["options"]=np.bincount((3*z["a"][1,select]+z["b"][1,select])[mask],minlength=9).reshape(3,3).tolist()
    summary["duplicate_changes"]=int(((z["points"][0,select]!=z["points"][3,select])&mask).sum())
    return summary

def pooled(datasets):
    z={k:np.concatenate([b[k] for b in datasets],axis=-1) for k in datasets[0]}
    return dict(clean=summary(z,z["role"]<8),stress=summary(z,(z["role"]>=8)&(z["role"]<16)),
                selfplay={r:summary(z,z["role"]==16+i) for i,r in enumerate(("read","model","fixed"))})
def main():
    plan=read(OUT/"test.json")
    for f,h in plan["sources"].items():assert digest(ROOT/f)==h
    result=dict(plan=digest(OUT/"test.json"),primary=plan["target"],audit=digest(Path(__file__)))
    zs=[]
    for k in ("verify","dr"):
        meta,z=domain(k,plan)
        result[k]=dict(**meta,**pooled([z]))
        zs.append(z)
        print(k,meta["onnx"],result[k]["clean"]["win_model_vs_avg"],flush=True)
    result["both"]=pooled(zs)
    (OUT/"closed.json").write_text(json.dumps(result,allow_nan=False,indent=2),"utf8")
    print(result["both"]["clean"]["results"],result["both"]["clean"]["win_model_vs_avg"])
if __name__=="__main__":main()
