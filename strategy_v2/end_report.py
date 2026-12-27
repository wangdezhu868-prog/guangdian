"""CPU-only evaluation of the two-stage policy, no optimization on test data."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"endplan"
MODEL=OUT/"model"
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()

def strata(board,diff,mask):
    """Pair by exact start and bootstrap layouts within each environment."""
    den=int(mask.sum())
    if den==0:raise ValueError("empty cohort")
    rng=np.random.default_rng(810040)
    total=0
    for tag in np.unique(board//10000):
        ids=board//10000==tag
        _,ix=np.unique(board[ids],return_inverse=True)
        n=ix.max()+1
        v=np.zeros((n,2))
        np.add.at(v,ix,np.stack([diff*mask,mask],1)[ids])
        total=total+v[rng.integers(n,size=(16384,n))].sum(1)
    net=int(diff[mask].sum())
    return dict(n=den,net=net,pp=100*net/den,ci=np.percentile(100*total[:,0]/total[:,1],[2.5,97.5]).tolist())

def pick(x,cut):
    return np.where(x.max(-1)>cut,x.argmax(-1),0)

def measure(d,mask,fixed,cut):
    ids=np.flatnonzero(mask)
    z={k:v[ids] for k,v in d.items()}
    n=len(ids)
    i=np.arange(n)
    a=z["first"];b=z["actual"]
    wins=z["win"].astype(int)
    constant=lambda j:np.full(n,j)
    plans={"read":(constant(0),constant(0)),"fixed":(constant(fixed[0]),constant(fixed[1])),
           "first_only":(a,constant(0)),"second_only":(constant(0),z["second"][:,0]),"full":(a,b)}
    obs={}
    for name,(j,k) in plans.items():
        def get(key):return z[key][i,j,k]
        outcome=wins[i,j,k]
        obs[name]=dict(won=int(outcome.sum()),won_regular=int((get("regular")[:,0]==z["side"]).sum()),
            gold=int((get("regular")[:,0]<0).sum()),risk=int(get("risk").any(1).sum()),
            vs_read=strata(z["board"],outcome-wins[:,0,0],np.ones(n,bool)))
    obs["full"]["vs_fixed"]=strata(z["board"],wins[i,a,b]-wins[:,fixed[0],fixed[1]],np.ones(n,bool))
    obs["full"]["vs_first_only"]=strata(z["board"],wins[i,a,b]-wins[i,a,0],np.ones(n,bool))
    recall={"first":z["cmd1"],"second":z["cmd2"][i,a]}
    response={}
    for j,key in enumerate(("first","second"),1):
        truth=z["mov1"] if j==1 else z["mov2"][i,a]
        cmd=recall[key]
        switch=z["change1"] if j==1 else z["change2"][i,a]
        prior=z["prior1"] if j==1 else z["prior2"][i,a]
        options=z["oa"][:,:,0,0] if j==1 else z["ob"][i,a,:,0]
        old=prior[i[:,None],np.maximum(options,0),1]
        moved=truth[:,1:]!=truth[:,:1]
        response[key]=dict(base_acc=float(np.mean(cmd[:,0].argmax(1)==truth[:,0])),
            base_old_proxy_acc=float(np.mean(old[:,0,:5].argmax(1)==truth[:,0])),
            options_acc=float(np.mean(cmd[:,1:].argmax(2)==truth[:,1:])),
            change_observed=moved.mean(0).tolist(),change_predicted=switch[:,1:].mean(0).tolist(),
            change_brier=float(((switch[:,1:]-moved)**2).mean()),
            change_old_proxy_brier=float(((old[:,1:,7]-moved)**2).mean()))
    report=dict(n=n,layouts=len(np.unique(z["board"])),plans=obs,response=response,
                choice_counts=np.bincount(a*3+b,minlength=9).reshape(3,3).tolist(),
                paired_first_preserved=int(((a==0)&(b==0)).sum()),different_children=int((np.ptp(z["second"],axis=1)>0).sum()),
                observed_leaves=wins.sum(0).tolist(),second_changed=int((b!=0).sum()))
    return report

def evaluate():
    m=read(MODEL/"fit.json");p=read(OUT/"plan.json")
    assert m["protocol"]==p and p["sha"]==digest(ROOT/"end_net.py") and not m["smoke"]
    assert m["decisions"]==digest(MODEL/"decisions.npz")
    for k,v in m["files"].items():
        assert v["sha"]==digest(MODEL/(k+".onnx")) and v["weights"]==digest(MODEL/(k+".pt"))
    with np.load(MODEL/"decisions.npz",allow_pickle=False) as s:d=dict(s)
    board=d["board"]
    ok=d["ok"];a=d["first"];b=d["actual"]
    assert np.array_equal(ok,(d["points"][...,0]>=0).all((1,2)))
    assert np.array_equal(d["win"],d["points"][...,0]==1)
    assert np.array_equal(a,pick(d["adv1"],p["cut"]))
    assert np.array_equal(d["second"],pick(d["adv2"],p["cut"]))
    assert np.array_equal(b,d["second"][np.arange(len(a)),a])
    for j in (1,2):
        q=d["q"+str(j)]
        expected=q-q[...,:1]-.5*d["sd"+str(j)]
        assert np.allclose(d["adv"+str(j)],expected,atol=1e-6)
    masks=dict(train=board%10<7,validation=board%10==7,holdout=board%10>=8)
    assert (d["oof"][masks["train"]&ok]>=0).all() and (d["oof"][~(masks["train"]&ok)]<0).all()
    fixed=list(map(int,np.unravel_index(d["win"][masks["train"]&ok].sum(0).argmax(),(3,3))))
    result=dict(model=digest(MODEL/"fit.json"),fixed=fixed,scope=p["primary"],
                cases=len(ok),valid=int(ok.sum()),primary="holdout full vs read")
    for k,v in masks.items():
        result[k]=measure(d,v&ok,fixed,p["cut"])
        result[k]["excluded"]=int((v&~ok).sum())
    (OUT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
    print(fixed,result["holdout"]["plans"]["full"],result["holdout"]["response"])
if __name__=="__main__":evaluate()
