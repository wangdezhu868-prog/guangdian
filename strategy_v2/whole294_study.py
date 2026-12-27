"""Post-hoc accounting only. No optimizer, no use of these layouts for model selection."""
from pathlib import Path
import hashlib,json
import numpy as np
from strategy_v2.watch_metric import estimate
OUT=Path(__file__).resolve().parent/"results"/"whole294"

def load(p):return json.loads(p.read_text("utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def population(tags):
    source=load(OUT/"protocol.json")
    groups=[]
    for tag in tags:
        h=OUT/tag
        meta=load(h/"results.json")
        assert meta["seal"]==sha(OUT/"comparison.json")
        item=[]
        for name in ("outcomes","policies","output"):
            p=h/(name+".npz")
            assert sha(p)==meta[name]
            with np.load(p,allow_pickle=False) as x:item.append(dict(x))
        groups.append(item)
    d,p,s=[{k:np.concatenate([row[k] for row in a]) for k in a[0]} for a in zip(*groups)]
    return d,p,s,source["roles"]

def transitions(d,p,m,base="read"):
    r=np.arange(len(m));a=p[base];b=p["whole"]
    use=m&d["valid"][r,a]&d["valid"][r,b]
    def take(k):return np.stack([d[k][r,a],d[k][r,b]],1).astype(int)
    score=take("score")
    lead=score[:,:,0]-score[:,:,1]
    assert np.array_equal(take("reg")[use],(lead[use]>0)) and np.array_equal(take("draw")[use],(lead[use]==0))
    # -1 unresolved gold. A shared tie breaker is used only after a draw.
    regular=1+np.sign(lead)
    trans=np.bincount((regular[use]@[3,1]),minlength=9).reshape(3,3)
    delta=lambda v:(v[:,1]-v[:,0])*use
    reg=delta(take("reg"))
    draw=delta(take("draw"))
    win=delta(take("win"))
    shared=(d["gold"]==d["side"]).astype(int)
    assert np.array_equal(win,reg+shared*draw)
    unresolved=(d["gold"]==-1)&d["gold_ok"]
    diff=delta(score[:,:,0])-delta(score[:,:,1])
    net=int(win.sum())
    out=dict(n=int(use.sum()),net=net,reg=int(reg.sum()),draw=int(draw.sum()),gold=int((draw*shared).sum()),
        unresolved=int((unresolved*draw).sum()),both_draw=int(trans[1,1]),matrix=trans.tolist(),
        created=int((draw>0).sum()),given_up=int((draw<0).sum()),both_nonreg=int((use&(regular<2).all(1)).sum()),
        margin=int(diff.sum()),ours=int(delta(score[:,:,0]).sum()),theirs=int(delta(score[:,:,1]).sum()))
    if out["draw"]:
        out["root"]=-out["reg"]/out["draw"]
    cols=dict(n=use,total=m)
    for i in (0,10,20,25,30,40,45,50,55,60,70,75,80,90,100):
        cols[f"p{i}"]=reg+draw*i*.01
    cols["lighter"]=win+draw*unresolved
    # Very conservative paired proxy: erase any win where our vehicle received any warning.
    for k in ("alert","match_alert"):
        cols[k+"_removed"]=delta(take("win")*(1-take(k)))
    out["sensitivity"]=estimate(d["board"],cols)
    out["flip"]={}
    for name,mask in [("won",win>0),("lost",win<0)]:
        change=score[:,1]-score[:,0]
        out["flip"][name]=dict(n=int(mask.sum()),only_ours=int((mask&(change[:,1]==0)).sum()),
            only_theirs=int((mask&(change[:,0]==0)).sum()),both=int((mask&(change!=0).all(1)).sum()),
            same_score=int((mask&(change==0).all(1)).sum()))
    return out

def behavior(d,p,s):
    r=np.arange(len(d["board"]));steps={}
    for stage in ("mid","late"):
        x={k[len(stage)+1:]:v for k,v in s.items() if k.startswith(stage+"_")}
        m=x["move"]
        original=x["direction"][:,0]
        shifted=x["direction"][:,1:]!=original[:,None]
        far=x["delta"]>=150.
        # Compare a stage substitution with exactly the same previous decisions.
        # At 105, freeze the 111 action to continue on both branches.
        a=p["selective"] if stage=="mid" else p["first_mid"]
        b=p["first_mid"] if stage=="mid" else p["whole"]
        assert (b-a==m*(3 if stage=="mid" else 1)).all()
        active=x["eligible"]&(m>0)
        assert d["valid"][r[active],a[active]].all() and d["valid"][r[active],b[active]].all()
        outcome=d["win"][r,b].astype(int)-d["win"][r,a]
        def tab(use):
            return dict(n=int(use.sum()),gain=int((outcome[use]>0).sum()),loss=int((outcome[use]<0).sum()),
                        net=int(outcome[use].sum()))
        idx=np.maximum(0,m-1)
        turn=shifted[r,idx];move=far[r,idx]
        groups={k:tab(active&mask) for k,mask in dict(neither=~turn&~move,turn_only=turn&~move,
            move_only=move&~turn,both=move&turn,depart=x["home"][:,0]&~x["home"][r,m],
            return_home=~x["home"][:,0]&x["home"][r,m],clear=m==1,deliver=m==2,all=m>0).items()}
        # Calibration at pre-set fixed probability bands, no fitting.
        def bins(pred,truth):
            rows=[]
            low=0.
            for high in (.1,.25,.5,.75,1.000001):
                use=(pred>=low)&(pred<high)&x["eligible"][:,None]
                n=int(use.sum())
                rows.append(dict(lo=low,n=n,correct=int(truth[use].sum()),mean=float(pred[use].mean()) if n else None))
                low=high
            assert sum(a["n"] for a in rows)==2*x["eligible"].sum()
            return rows
        # Does the joint head predict the original plan and response together?
        label=5*original[:,None]+x["direction"][:,1:]
        prior=x["response"][:,:1,:,None]*x["response"][:,1:,None,:]
        def likelihood(pred):
            q=np.take_along_axis(pred.reshape(-1,2,25),label[...,None],axis=2)[...,0]
            return float(-np.log(np.clip(q[x["eligible"]],1.e-7,1.)).mean())
        unaltered=(x["response"][:,0].argmax(-1)==original)
        steps[stage]=dict(n=int(x["eligible"].sum()),unchanged_acc=float(unaltered[x["eligible"]].mean()),events=groups,
                         joint_nll=likelihood(x["joint"]),product_nll=likelihood(prior),
                         change=bins(x["shift"],shifted),far=bins(x["displaced"],far))
    return steps

def report(tags):
    d,p,s,roles=population(tags)
    ext=d["role"]<8
    z=transitions(d,p,ext)
    k=transitions(d,p,ext,"selective")
    root=OUT/("report.json" if len(tags)>1 else tags[0]+"/results.json")
    current=load(root)
    main=current.get("paired",current)
    for record,field,ref in [(z,"external","read"),(k,"against_first","selective")]:
        pair=main[field]
        assert pair["n"]==record["n"] and pair["effects"]["whole_"+ref+"_win"]["net"]==record["net"]
        assert pair["changes"]["whole_"+ref]["plus"]==record["flip"]["won"]["n"]
        assert pair["changes"]["whole_"+ref]["minus"]==record["flip"]["lost"]["n"]
    result=dict(source=sha(root),regular_order=["loss","tie","win"],read=z,selective=k,behavior=behavior(d,p,s))
    return result
if __name__=="__main__":
    import sys
    assert sys.argv[1:] in ([],["--preview"])
    preview=len(sys.argv)>1
    a=report(["standard"] if preview else ["standard","random"])
    if not preview:
        dst=OUT/"study.json"
        if dst.exists():assert load(dst)==a
        else:dst.write_text(json.dumps(a,indent=2,allow_nan=False),"utf8")
    print(json.dumps({k:a["read"][k] for k in ("matrix","net","reg","draw","gold","unresolved","flip")}))
