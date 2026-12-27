"""Matched same-split controls, prior network and observational updates."""
import numpy as np
from strategy_v2.relay_data import checked,make
from strategy_v2.relay_tree import features,truth,predict,action,weights
from strategy_v2.relay_report import group
from strategy_v2.relay_protocol import OUT,MODEL,ROOT,digest,save,read
from strategy_v2.relay_rules import ARM_INDEX
from strategy_v2.watch_metric import auc,categorical,estimate
def report(y,q):
    return dict(n=len(y),old=categorical(q[:,:5],y[:,:5].argmax(1)),observed=categorical(q[:,5:10],y[:,5:10].argmax(1)),
        auc=auc(q[:,10],y[:,10]),brier=float(((q[:,10]-y[:,10])**2).mean()))
def effect(y,a,b,ids):
    # Changes are A-B. Preserve both candidate actions and all roles together on each board.
    fail=lambda q:((q[:,5:10]-y[:,5:10])**2).sum(1)
    err=lambda q:(q[:,10]-y[:,10])**2
    acc=lambda q:(q[:,5:10].argmax(1)==y[:,5:10].argmax(1)).astype(float)
    ok=np.ones(len(y))
    z=estimate(ids,dict(n=ok,total=ok,acc=acc(a)-acc(b),brier=fail(a)-fail(b),shift_brier=err(a)-err(b)))
    for k in ("brier","shift_brier"):
        z[k]=dict(diff=z[k]["pp"]/100,ci=(np.asarray(z[k]["ci"])/100).tolist())
    return z
def main():
    assert digest(ROOT/"relay_tree.py")==read(MODEL/"reference.json")["source"]
    d,_=checked("random")
    z=make(d)
    with np.load(OUT/"predictions.npz",allow_pickle=False) as h:v=dict(h)
    assert digest(OUT/"predictions.npz")==read(OUT/"report.json")["second"]["archive"]
    assert np.array_equal(v["selected"],2*np.arange(len(d["control"]))+np.maximum(0,d["control"].astype(int)-1))
    assert np.array_equal(v["pair_label"],z["pair"])
    assert np.array_equal(v["dir_label"],z["direction"]) and np.array_equal(v["event_label"],z["event"])
    y=truth(z)
    x=z["x"]
    arm=z["arm"]
    # The initial distributions here are frozen pulse forecasts before any steering.
    p=x[:,0,66:]
    q=np.column_stack((p[:,15:20],p[:,30:35],p[:,41]))
    assert np.allclose(q[:,:5].sum(1),1.,atol=.0001) and np.allclose(q[:,5:10].sum(1),1.,atol=.0001)
    all_p={"pulse":q}
    for t in (1,5,11):
        q=v["pair"][:,t-1].reshape(-1,5,5)
        all_p["gru"+str(t)]=np.column_stack((q.sum(2),q.sum(1),1-np.trace(q,axis1=1,axis2=2)))
        tree=predict(features(x,t),weights(t))
        all_p["tree"+str(t)]=tree[:,:11]
    clean=z["clean"]&d["valid"].all(1)[z["i"]]
    distinct=(arm==1)|(d["first_option"][z["i"],1]!=d["first_option"][z["i"],2])
    groups={}
    for key,use in (("external",z["role"]<8),("distinct",(z["role"]<8)&distinct),("selfplay",z["role"]>=8),
                    ("selected",(z["role"]<8)&(arm==d["control"][z["i"]]))):
        m=clean&use
        groups[key]=dict(info={k:report(y[m],q[m]) for k,q in all_p.items()})
        for a,b in [("gru5","gru1"),("gru11","gru1"),("gru11","tree11"),("gru5","tree5")]:
            groups[key][a+"_vs_"+b]=effect(y[m],all_p[a][m],all_p[b][m],z["board"][m])
    idx=v["selected"]
    first=d["control"]
    j=action(tree,z["legal"])[idx]
    tree_arm=ARM_INDEX[first,j]
    plans=dict(selective=first,relay=v["relay"],trees=tree_arm)
    for key,mask in [("external",d["role"]<8),("selfplay",d["role"]>=8)]:
        groups[key]["trial"]=group(d,mask,plans,[("trees","selective"),("trees","relay")],True)
    save(OUT/"comparison.json",dict(reference=digest(MODEL/"reference.json"),source=digest(ROOT/"relay_compare.py"),
            predictions=digest(OUT/"predictions.npz"),groups=groups))
    print(groups["external"]["info"])
if __name__=="__main__":main()
