"""CPU audit of simultaneous control, adjudication, role alignment and paired estimates."""
from pathlib import Path
import csv,json,sys
from hashlib import sha256
import numpy as np
BASE=Path(__file__).resolve().parent/"results/reply294/duel"
def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text("utf-8"))
def interval(a):
    # The only independent unit here is a complete layout with both colours.
    z=np.asarray(a,float).reshape(-1,2).mean(1)
    rng=np.random.default_rng(294105)
    b=np.concatenate([z[rng.integers(0,len(z),(256,len(z)))].mean(1) for _ in range(64)])
    return dict(points=float(a.sum()),pp=float(100*z.mean()),ci=(100*np.quantile(b,[.025,.975])).tolist())
def scores(q,c,v):
    x,y=np.moveaxis(q[...,4:].reshape(*q.shape[:2],32,3)[...,:2],-1,0)
    hit=(y>.7335)&(y<1.2665)&np.where(c[:,None]==1,(x>.0335)&(x<.3665),(x>2.6335)&(x<2.9665))
    return np.stack([(hit*v[:,None]*(c[:,None]==i)).sum(-1) for i in (1,2)],-1)
def read_verified(name,BASE):
    m=read(BASE/(name+".json"));p=read(BASE/"plan.json")
    assert m["plan"]==digest(BASE/"plan.json") and m["sha"]==digest(BASE/(name+".npz"))
    assert p["controller"]==digest(BASE.parent/"comparison.json")
    if name=="match":assert m["seed"]==p["base"] and m["n"]==p["n"]
    with np.load(BASE/(name+".npz"),allow_pickle=False) as f:d=dict(f)
    n=2*m["n"];r=np.arange(n);s=r%2
    assert np.array_equal(d["board"],m["seed"]+r//2) and np.array_equal(d["side"],s)
    for k in ("initial","dr","delay","color","value"):assert np.array_equal(d[k][::2],d[k][1::2]),k
    pairs=np.array(p["pairs"])
    b=len(pairs)
    perm=np.argsort(np.random.default_rng(m["seed"]+81+342).random((b,n)),axis=0)
    assert np.array_equal(perm,d["allocation"])
    assert (d["scenario"]==np.arange(b)).all()
    assert np.array_equal(d["modes"][r,:,s],np.tile(pairs[:,0],(n,1)))
    assert np.array_equal(d["modes"][r,:,1-s],np.tile(pairs[:,1],(n,1)))
    assert (d["mid_actions"]==d["mid_actions"][:,:1]).all()
    assert (d["mid_ok"]==d["mid_ok"][:,:1]).all()
    for h in ("mid","late"):
        sel=np.take_along_axis(d[h+"_actions"],d["modes"][...,None],axis=-1)[...,0]
        assert np.array_equal(d[h],sel) and np.isin(sel,[0,1,2]).all()
        assert not d[h+"_actions"][~d[h+"_ok"]].any()
    x=d["points"];ok=x>=0
    assert (d["health"][ok]==0).all() and (d["settled"][ok]>0).all()
    assert np.isfinite(d["cmd"][ok]).all() and np.isfinite(d["final"][ok]).all()
    q=scores(d["final"],d["color"],d["value"])
    assert np.array_equal(q[ok],d["score"][ok])
    gap=q[r,:,s]-q[r,:,1-s]
    truth=np.where(gap==0,-1,np.where(gap>0,s[:,None],1-s[:,None]))
    assert (truth[ok]==d["winner"][ok]).all()
    assert np.array_equal(.5+.5*np.sign(gap[ok]),x[ok])
    keep=np.repeat(ok.reshape(-1,b*2).all(1),2)
    assert keep.any()
    total=d["warnings"][r,:,s].sum(-1)
    base=d["base_alert"][r,s].sum(-1)
    assert (total>=base[:,None])[ok].all()
    return m,p,d,r,s,b,n,x,ok,keep,total,base

def verify(name="match"):
    m,p,d,r,s,b,n,x,ok,keep,total,base=read_verified(name,BASE)
    z=x[keep]
    warning=(total>base[:,None])[keep]
    def action(idx,side):
        return d["mid"][r,idx,side]*3+d["late"][r,idx,side]
    labels=["reply_vs_whole","whole_vs_whole","reply_vs_reply","network_vs_whole","repeat"]
    table={}
    for i,k in enumerate(labels):
        y=z[:,i];a=z[:,1]
        table[k]=dict(n=len(y),win=int((y==1).sum()),draw=int((y==.5).sum()),loss=int((y==0).sum()),
           red=float(100*y[::2].mean()),white=float(100*y[1::2].mean()),rate=interval(y),
           vs_control=interval(y-a),improved=int((y>a).sum()),worse=int((y<a).sum()),
           ours_changed=int((action(i,s)!=action(1,s))[keep].sum()),
           theirs_changed=int((action(i,1-s)!=action(1,1-s))[keep].sum()),
           warnings=int(warning[:,i].sum()),alert_vs_control=interval(warning[:,i].astype(float)-warning[:,1]),
           all_warnings=int((total[keep,i]>0).sum()))
    info=dict(plan=m["plan"],archive=m["sha"],games=n*b,valid=int(ok.sum()),complete=int(keep.sum()//2),
           incomplete=int((~keep).sum()//2),timing=m["seconds"],comparisons=table,
           note="Candidate view. Rates = 100*(wins+draws/2)/games, 95% percentile interval resampling paired layouts 16384 times. Regulation only. Warnings are candidate-side episodes after 102 s, not official penalties.")
    if name=="match":
        path=BASE/"pairs.csv"
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow("seed side arm complete valid first other_first mid other_mid late other_late score other_score points warnings_after_102".split())
            for j in range(n):
                a=s[j]
                for i,k in enumerate(labels):
                    w.writerow([d["board"][j],a,k,int(keep[j]),int(ok[j,i]),d["first"][j,a],d["first"][j,1-a],
                         *[d[h][j,i,t] for h in ["mid","late","score"] for t in [a,1-a]],x[j,i],int(total[j,i]-base[j])])
        info["csv"]=digest(path)
        path=BASE/"stats.json"
        if path.exists():assert info==read(path)
        else:path.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    return info
if __name__=="__main__":
    info=verify(*sys.argv[1:])
    print(json.dumps(dict(complete=info["complete"],valid=info["valid"],primary=info["comparisons"]["reply_vs_whole"])))
