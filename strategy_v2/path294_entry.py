"""Exploratory test of activation at 36 s. Does not train or change a policy.
With no intervention request at 36 s, follow whole from the very beginning.
Otherwise follow the chosen policy through all remaining decisions. No splicing.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/fuse294"
DUEL=ROOT/"results/duel294/deployment"
LOCK=OUT/"entry_plan.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text("utf8"))
def plan():
    return dict(source=sha(Path(__file__)),model=sha(DUEL/"seal.json"),
        previous=sha(ROOT/"results/shift294/summary.json"),primary="dueling vs whole on all eligible external starts",
        route="At t=36 run the very same decision. If the request is 0, use whole for the rest of the match. Otherwise use dueling for the rest. PPO gold.",
        before="Choice fixed during GPU collection, after seeing shift294, before reviewing any duel match outcomes. No promotion.",
        others=["dueling vs always-eligible dueling","blind selection vs whole and blind","GRU and tree on known development boards"],
        method="As shift294_eval.bootstrap. Paired by board within domain, 16384, seed 470. Descriptive only.")
def lock():
    if (DUEL/"summary.json").exists():raise ValueError("deployment results already present")
    with LOCK.open("x",encoding="utf8") as f:json.dump(plan(),f,indent=2)
    print(sha(LOCK))
def compare(rows,index):
    enabled=np.array([r["act"][index][0]>0 for r in rows])
    def vector(k):
        t=np.array([r[k] for r in rows])
        if k=="alarm":t=(t>0).astype(int)
        return np.column_stack((t[:,0],t[:,index],np.where(enabled,t[:,index],t[:,0])))
    wins=vector("win");warn=vector("alarm")
    g=np.array([r["board"] for r in rows])
    noise=np.array([r["noise"] for r in rows])
    rng=np.random.default_rng(470)
    num=np.zeros((16384,2));den=np.zeros(16384)
    diff=wins[:,2,None]-wins[:,:2]
    by={}
    for k in (0,1):
        s=noise==k
        boards,idx=np.unique(g[s],return_inverse=True)
        assert len(boards)==24
        take=rng.integers(0,len(boards),(len(num),len(boards)))
        for i in range(2):num[:,i]+=np.bincount(idx,weights=diff[s,i])[take].sum(1)
        den+=np.bincount(idx)[take].sum(1)
        by[str(k)]=diff[s].sum(0).tolist()
    ci=np.percentile(num/den[:,None]*100,[2.5,97.5],axis=0).T
    return dict(n=len(rows),active=int(enabled.sum()),wins=wins.sum(0).tolist(),alarms=warn.sum(0).tolist(),
           plus=(diff>0).sum(0).tolist(),minus=(diff<0).sum(0).tolist(),delta=diff.sum(0).tolist(),
           pp=(100*diff.mean(0)).tolist(),ci95=ci.tolist(),domains=by)
def evaluate(dev):
    assert plan()==read(LOCK)
    file=OUT/("path_preview.html" if dev else "paths.html")
    if not dev:assert read(OUT/"paths.json")["hash"]==sha(file)
    cases=json.loads(file.read_text("utf8").split('<script id="data" type="application/json">')[1].split('</script>')[0])
    result={}
    for i,k,name in ((2,2,"gru"),(2,1,"tree"),(1,1,"dueling"),(1,2,"blind")):
        if dev and i==1:continue
        rows=[c for c in cases if c["net"]==i]
        p=DUEL if i==1 else ROOT/"results/shift294"
        src=read(p/"summary.json")["primary"]
        z=compare(rows,k)
        assert z["n"]==src["n"]
        for j in (0,k):
            r=list(src["arms"].values())[j]
            assert (r["win"],r["alerts"])==(z["wins"][int(j>0)],z["alarms"][int(j>0)])
        assert z["active"]==len(rows)-r["choices"][0][0]
        result[name]=z
        print(name,z)
    if not dev:
        dest=OUT/"entry.json"
        data=dict(protocol=sha(LOCK),replay=sha(file),groups=result)
        if dest.exists():assert data==read(dest)
        else:
            with dest.open("x",encoding="utf8") as f:json.dump(data,f,indent=2)
if __name__=="__main__":
    if "lock" in sys.argv:lock()
    else:evaluate("--development" in sys.argv)
