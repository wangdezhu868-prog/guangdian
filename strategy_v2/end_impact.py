"""Exploratory diagnostics. Do not use retrospective strata to select competitive controllers."""
from strategy_v2.end_audit import OUT,MODEL,digest,read,boot,domain
import numpy as np
import json

def contrasts(board,mask,columns):
    # Sample all board clusters even when the subgroup happens to be absent.
    x=np.stack([mask,*[mask*y for y in columns.values()]],1)
    if mask.sum()==0:return {"count":0}
    draw=boot(board,x)
    draw=draw[draw[:,0]>0]
    result={"count":int(mask.sum()),"boards":len(np.unique(board[mask]))}
    for i,k in enumerate(columns,1):
        result[k]=dict(net=float(x[:,i].sum()),mean=float(x[:,i].sum()/mask.sum()),
               ci=np.percentile(draw[:,i]/draw[:,0],[2.5,97.5]).tolist())
    return result

def auc(y,q):
    # Equal scores count as half a pair. No threshold fitting here.
    u=q[y];v=q[~y]
    if not len(u)*len(v):return None
    delta=u[:,None]-v
    return float((np.sign(delta).mean()+1)*.5)

def offline():
    hold=read(OUT/"audit.json")["holdout"]
    fit=read(MODEL/"fit.json")
    assert digest(MODEL/"decisions.npz")==fit["decisions"]
    with np.load(MODEL/"decisions.npz") as f:
        mask=f["ok"]&(f["board"]%10>=8)
        d={k:f[k][mask] for k in f.files}
    n=len(d["board"])
    assert n==hold["n"]
    i=np.arange(n);a=d["first"];b=d["actual"]
    wins=d["win"]
    answer={"n":n,"scope":"Exploratory, same boards as endplan holdout. No extra matches."}
    for j in (1,2):
        v=d["mov1"] if j==1 else d["mov2"][i,a]
        q=d["change1"] if j==1 else d["change2"][i,a]
        key="first" if j==1 else "second"
        observed=v[:,1:]!=v[:,:1]
        predicted=q[:,1:]
        y=observed.flatten();prob=predicted.flatten()
        out=dict(roc_auc=auc(y,prob),change_rate=float(y.mean()),predicted=float(prob.mean()),
                 brier=float(((y-prob)**2).mean()),always_training_rate=None)
        # Keep the reference rate independent of holdout labels. Second-node
        # training reference pools all three first actions, not selected ones.
        with np.load(MODEL/"decisions.npz") as f:
            train=f["ok"]&(f["board"]%10<7)
            labels=f["mov"+str(j)][train].reshape(-1,3)
            rate=(labels[:,1:]!=labels[:,:1]).mean()
        out.update(always_training_rate=float(rate),constant_brier=float(((y-rate)**2).mean()))
        bins=[]
        for low,high in ((0.,.1),(.1,.2),(.2,.3),(.3,.4),(.4,1.001)):
            g=(prob>=low)&(prob<high)
            if g.any():bins.append([low,high,int(g.sum()),float(prob[g].mean()),float(y[g].mean())])
        out["calibration"]=bins
        answer[key]=out
    # Same physical option in the central band, though the recorded action ID
    # will be different at the second observation. This control is only valid
    # before the second decision or with the unmodified continuation.
    both=d["oa"][:,1,0,0]==1
    answer["same_raid"]=contrasts(d["board"],both,dict(
        spontaneous=d["mov1"][:,1]!=d["mov1"][:,2],
        vs_keep=d["mov1"][:,1]!=d["mov1"][:,0],
        outcome=wins[:,1,0]-wins[:,2,0]))
    for k,name in ((2,"draw"),(3,"recall")):
        allowed=d["oa"][:,1,0,0]==k
        answer[name]=contrasts(d["board"],allowed,dict(
            direction=d["mov1"][:,1]!=d["mov1"][:,0],
            predicted=d["change1"][:,1],vs_continue=wins[:,1,0]-wins[:,0,0],
            vs_raid=wins[:,1,0]-wins[:,2,0]))
    answer["second_conditioned"]=int(((a!=0)&(b!=d["second"][:,0])).sum())
    answer["actual_other_first"]=int((a!=0).sum())
    answer["second_effect"]=contrasts(d["board"],np.ones(n,bool),
          dict(added=wins[i,a,b]-wins[i,a,0],from_first=wins[i,a,0]-wins[:,0,0]))
    return answer

def compare(z):
    def effect(k):
        a,b,_,d=z[k].astype(float)
        return b-(a+d)*.5
    chosen=np.where(z["role"]<8)[0];late=np.where((z["role"]>=8)&(z["role"]<16))[0]
    assert np.array_equal(z["board"][chosen],z["board"][late])
    assert np.array_equal(z["role"][chosen]+8,z["role"][late])
    keep=z["valid"].all(0)[chosen]&z["valid"].all(0)[late]
    cols={}
    for k in ("win","risk","reg","gold"):
        fields=effect(k)
        cols["sensor_interaction_"+k]=fields[late]-fields[chosen]
    cols["net_model_difference"]=z["win"][1,late].astype(float)-z["win"][1,chosen].astype(float)
    cols["first_change"]=z["a"][1,late]!=z["a"][1,chosen]
    cols["second_change"]=z["b"][1,late]!=z["b"][1,chosen]
    cols["raw_reg_diff"]=z["margin"][1,late]-z["margin"][1,chosen]
    return contrasts(z["board"][chosen],keep,cols)

def main():
    p=read(OUT/"test.json")
    audit=read(OUT/"closed.json")
    allrows=[]
    result={"closed":digest(OUT/"closed.json"),"offline":offline(),"scope":"Secondary complete-case difference-in-differences, no guarantee of field gains."}
    for key in ("verify","dr"):
        m,z=domain(key,p)
        assert m["sha"]==audit[key]["sha"]
        allrows.append(z)
        result[key]=compare(z)
    arrays={k:np.concatenate([v[k] for v in allrows],axis=-1) for k in allrows[0]}
    result["pooled"]=compare(arrays)
    (OUT/"impact.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
    print(result["pooled"]["sensor_interaction_win"])
if __name__=="__main__":main()
