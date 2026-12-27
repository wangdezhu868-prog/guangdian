"""Primary matched comparison of the precommitted selective override, and secondary play on random."""
from strategy_v2.relay_data import checked,make
from strategy_v2.relay_rules import ARM_INDEX,choose,utility,LABELS
from strategy_v2.relay_protocol import digest,read,save,OUT,MODEL,ROOT,LOCK,ROSTER,SETS
from strategy_v2.relay_live import Reaction
from strategy_v2.pulse_data import join
from strategy_v2.watch_metric import estimate,auc,categorical
from strategy_v2.lanes_motion import steer
import numpy as np

def common(d):
    return {k:d[k] for k in ("board","role","side","gate","control","opens","valid","win","alert",
                            "lead","reg","points","draw","warnings","first_act","actual")}
def routes(d):
    x=d["control"]
    return dict(old=d["gate"].astype(int),selective=x,hold=np.zeros_like(x),repeat=np.full_like(x,3))
def group(d,scope,arms,comparisons,complete=False):
    total=int(scope.sum())
    r=np.arange(len(scope))
    use=scope.copy()
    for a in arms.values():use&=d["valid"][r,a]
    if complete:use&=d["valid"].all(1)
    ans=dict(total=total,n=int(use.sum()),plans={},change={})
    if not use.any():return ans
    cols=dict(count=use,total=scope)
    def take(k,key):
        return d[k][r,arms[key]].astype(float)
    for key,q in arms.items():
        action=q[use]
        b=ans["plans"][key]={k:float(take(k,key)[use].sum()) for k in
                          ("win","reg","points","draw","lead","alert","warnings")}
        b.update(first=np.bincount(np.asarray([0,1,2,0,1,1,2,2])[action],minlength=3).tolist(),
                 second=np.bincount(d["actual"][r,q][use],minlength=3).tolist())
    for a,b in comparisons:
        name=a+"_"+b
        for k in ("win","points","alert","reg","draw"):
            cols[name+"_"+k]=(take(k,a)-take(k,b))*use
        diff=take("win",a)-take("win",b)
        ans["change"][name]=dict(n=int(((arms[a]!=arms[b])&use).sum()),plus=int(((diff>0)&use).sum()),
             minus=int(((diff<0)&use).sum()))
    a,b=comparisons[0]
    def fill(key,j):return np.where(take("valid",key)>0,take("win",key),j)
    for j in (0,1):
        cols["worst_"+str(j)]=(fill(a,j)-fill(b,1-j))*scope*(arms[a]!=arms[b])
    ans["effect"]=estimate(d["board"],cols)
    return ans
def main_pair(d,scope):
    x=routes(d)
    return group(d,scope,{k:x[k] for k in ("old","selective")},[("selective","old")])

def first_pass(d):
    x=routes(d)
    ext=d["role"]<8
    y=main_pair(d,ext)
    repeat=group(d,ext,x,[("selective","old"),("selective","hold"),("old","hold"),("repeat","hold")])
    q=group(d,ext&d["opens"],x,[("selective","old"),("selective","repeat"),("repeat","old")])
    internal=main_pair(d,~ext)
    result=dict(external=y,opens=main_pair(d,ext&d["opens"]),complete=repeat,triggered_check=q,
           selfplay=internal,internal_trigger=main_pair(d,~ext&d["opens"]))
    return result

def motion(d):
    out=dict(samples=0,changed=0,index_mismatch=0,max_error=0.)
    for prefix in ("first_",""):
        if prefix:active=d["first_act"]>0
        else:active=(d["arm"]>0)&(d["first_act"][:,1:2]>0)
        codes=d[prefix+"adjust"]
        req=d[prefix+"local"]
        assert not codes[~active].any() and np.array_equal(req[~active][:,:,7:9],req[~active][:,:,9:])
        v=req[active].reshape(-1,11)
        w=codes[active].reshape(-1)
        for j in range(0,len(w),20000):
            s=v[j:j+20000]
            q,ix=steer(np,s[:,:2],s[:,2:7],s[:,7:9])
            out["samples"]+=len(q)
            out["changed"]+=int((ix>0).sum())
            out["index_mismatch"]+=int((ix!=w[j:j+len(ix)]).sum())
            out["max_error"]=max(out["max_error"],float(abs(q-s[:,9:11]).max()))
    return out

def forecasts(model,x):
    return [np.concatenate(k) for k in zip(*(model.infer(z) for z in np.array_split(x,36)))]

def diagnostics(samples,y,mask):
    q=np.flatnonzero(mask)
    out=dict(n=len(q),entry=[],response=[])
    u=samples["pair"][q]
    true=u%5
    original=u//5
    altered=true!=original
    for j in (0,4,10):
        pred=y[0][q,j].reshape(-1,5,5)
        ps=1-np.trace(pred,axis1=1,axis2=2)
        out["entry"].append(dict(baseline=categorical(pred.sum(2),original),observed=categorical(pred.sum(1),true),
           joint=categorical(pred.reshape(-1,25),u),changed=int(altered.sum()),shift_auc=auc(ps,altered),
           shift_brier=float(((ps-altered)**2).mean()),null=float(altered.mean()*(1-altered.mean()))))
    for j in range(3):
        actual=samples["direction"][q,:,j]
        shift=actual[:,1:]!=actual[:,:1]
        event=samples["event"][q,:,j]
        v=y[3][q,:,j]
        out["response"].append(dict(**categorical(y[1][q,:,j],actual),baseline=categorical(y[1][q,0,j],actual[:,0]),
           majority=float(np.bincount(actual.ravel()).max()/actual.size),shift_auc=auc(y[2][q,:,j],shift),
           shift_brier=float(((y[2][q,:,j]-shift)**2).mean()),shifted=int(shift.sum()),null=float(shift.mean()*(1-shift.mean())),
           zone=categorical(y[6][q,:,j],samples["zone"][q,:,j]),
           only_back=int((event[:,:,0]==1).sum()),only_leave=int((event[:,:,1]==1).sum()),
           back_auc=auc(v[:,:,0,1],event[:,:,0]==1),leave_auc=auc(v[:,:,1,1],event[:,:,1]==1)))
    actual=samples["reg"][q]*.5
    diff=actual[:,1:]-actual[:,:1]
    out.update(gain_rmse=float(((utility(y)[q]-diff)**2).mean()**.5),zero_rmse=float((diff**2).mean()**.5),
        gate=y[7][q].mean(0).tolist(),by_arm=np.bincount(samples["arm"][q],minlength=3).tolist())
    return out
def evaluate(d):
    fit=read(MODEL/"trained.json")
    assert fit["plan"]==digest(OUT/"fit.json")
    assert not set(fit["boards"])&set(d["board"])
    model=Reaction(MODEL)
    samples=make(d)
    y=forecasts(model,samples["x"])
    for j in (1,5):
        prefix=model.infer(samples["x"][:32,:j])[0]
        assert np.allclose(prefix,y[0][:32,:j],atol=2.e-5)
    main,raw,val=choose(y,samples["legal"])
    # Pick only from the branch actually executed at 102 s.
    rows=np.arange(len(d["board"]))
    first=d["control"]
    sel=rows*2+np.maximum(0,first-1)
    assert (samples["i"][sel]==rows).all()
    q=first>0
    assert (samples["arm"][sel[q]]==first[q]).all()
    plans=dict(selective=first,old=d["gate"].astype(int))
    for key,a in [("relay",main),("raw",raw),("force_clear",np.ones_like(main)),("force_delivery",np.full_like(main,2))]:
        move=np.where(q&samples["legal"][sel],a[sel],0)
        plans[key]=ARM_INDEX[first,move]
        assert np.array_equal(d["actual"][rows,plans[key]],move)
    comps=[(a,"selective") for a in ("relay","raw","force_clear","force_delivery")]+[("relay","old")]
    ext=d["role"]<8
    output={}
    for k,v in [("all",ext),("trigger",ext&q),("probe",ext&(first==1)),("direct",ext&(first==2)),("internal",~ext)]:
        output[k]=group(d,v,plans,comps,True)
    for k,v in [("external",samples["role"]<8),("internal",samples["role"]>=8),
           ("voice",q[samples["i"]]&(samples["arm"]==first[samples["i"]])&(samples["role"]<8))]:
        output["pred_"+k]=diagnostics(samples,y,v&samples["clean"]&d["valid"].all(1)[samples["i"]])
    np.savez_compressed(OUT/"predictions.npz",**dict(zip(LABELS,y)),**plans,val=val,selected=sel,
         mask=samples["clean"],pair_label=samples["pair"],dir_label=samples["direction"],event_label=samples["event"])
    output["archive"]=digest(OUT/"predictions.npz")
    return output
def main():
    collection=[]
    out=dict(protocol=digest(LOCK),source=digest(ROOT/"relay_report.py"))
    for tag in SETS:
        d,proof=checked(tag)
        proof["velocity"]=motion(d)
        small=common(d)
        z=out[tag]=first_pass(small)
        z["proof"]=proof
        collection.append(small)
        if tag=="random":
            out["second"]=evaluate(d)
        else:
            # Recompute the original pre-outcome choice off-device too.
            from strategy_v2.relay_data import from_prefix
            from_prefix(d)
        del d
    data=join(collection)
    out["paired"]=first_pass(data)
    out["by_role"]={role:main_pair(data,data["role"]==j) for j,role in enumerate(ROSTER)}
    p=out["paired"]["external"]
    out["passed"]=bool(p["effect"]["selective_old_win"]["ci"][0]>0 and p["effect"]["selective_old_alert"]["net"]<=0)
    save(OUT/"report.json",out)
    print("primary",p["n"],p["effect"]["selective_old_win"],"pass",out["passed"])
    print("secondary",out["second"]["all"]["effect"]["relay_selective_win"])
if __name__=="__main__":main()
