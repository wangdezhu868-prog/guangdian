"""Diagnostic decomposition on the locked, held domains. No outputs feed back into selection."""
import numpy as np
from strategy_v2.reserve_protocol import ROOT,OUT,ROSTER,digest,save,read
from strategy_v2.reserve_data import checked,parents,in_goal
from strategy_v2.pulse_data import join
from strategy_v2.watch_metric import estimate,auc
def inputs(tag,report):
    d,proof=checked(tag)
    p=OUT/tag/"decisions.npz"
    assert digest(p)==report[tag]["decisions"] and proof["sample"]==report[tag]["proof"]["sample"]
    with np.load(p,allow_pickle=False) as f:z=dict(f)
    return d,z
def audit(d,z):
    n=len(d["board"])
    row=np.arange(n)
    chosen=z["reserve"]
    a,b=chosen//3,chosen%3
    ext=(d["role"]<8)
    clean=d["valid"].all(1)
    assert np.array_equal(a,z["request"]//3)
    assert np.array_equal(b,z["nextmove"][3*row+a])
    take=lambda k,j:d[k][row,j]
    def response(late):
        option=b if late else a
        j=row*3+a if late else row
        base=3*a if late else np.zeros(n,int)
        actual=chosen if late else a
        k="late_" if late else "mid_"
        u=z[k+"pair_label"][j,option,1]
        changed=u//5!=u%5
        p=z[k+"change"][j,option,1]
        # Compare opposing centres three seconds later, from the same physical fork.
        mm=d["mm" if late else "mid_mm"][:,:,4,:4].astype(float).reshape(n,-1,2,2)
        delta=mm[row,actual,1-d["side"]]-mm[row,base,1-d["side"]]
        assert not changed[option==0].any()
        return changed,p,np.linalg.norm(delta,axis=1)
    x,y,dm=response(False)
    f,g,dl=response(True)
    own=d["color"]==d["side"][:,None]+1
    goal=in_goal(d["mid_position"][:,0],d["color"])
    had=goal&own
    kept=in_goal(d["final"][:,0],d["color"])
    altered=in_goal(take("final",chosen),d["color"])
    lost=(had&kept&~altered)
    rescued=had&~kept&altered
    flights=~goal&own
    score=d["score"][:,0];end=take("score",chosen)
    delta=take("win",chosen).astype(int)-d["win"][:,0].astype(int)
    common=dict(board=d["board"],role=d["role"],side=d["side"],id=chosen,clean=clean,ext=ext,delta=delta,
      intended=z["request"],commit=z["commit"],revised=take("win",chosen).astype(int)-take("win",z["commit"]).astype(int),
      score_delta=end-score,at105=d["mid_info"][:,0,2:4],lost=(lost*d["value"]).sum(1),
      rescued=(rescued*d["value"]).sum(1), missed=(flights&kept&~altered).any(1),won=(flights&~kept&altered).any(1),
      moved105=x,moved111=f,p105=y,p111=g,mm105=dm,mm111=dl,
      early_gain=z["midval"][row,z["request"]],gain=take("points",chosen)-d["points"][:,0],
      projected=take("points",z["commit"])-d["points"][:,0],
      both_alert=take("alert",chosen)&d["alert"][:,0],repeat_diff=(d["score"][:,0]!=d["score"][:,9]).any(1))
    return common

def explain(z):
    use=z["ext"]&z["clean"]
    order=z["id"]
    changed=order>0
    both=changed&use
    difference=z["delta"]
    def grp(q):
        ok=q&use
        m=z["score_delta"][ok]
        return dict(n=int(ok.sum()),plus=int((difference[ok]>0).sum()),minus=int((difference[ok]<0).sum()),
           gain=float(z["gain"][ok].sum()),lead=m.sum(0).tolist(),new_loss=int((z["lost"][ok]>0).sum()),
           new_save=int((z["rescued"][ok]>0).sum()),not_converted=int(z["missed"][ok].sum()),
           converted=int(z["won"][ok].sum()))
    out=dict(overall=grp(changed),by_route=[grp(order==j) for j in range(9)],losses=grp(difference<0),
             wins=grp(difference>0),both=int(z["both_alert"][use].sum()),repeat_diff=int(z["repeat_diff"][use].sum()))
    mt=z["intended"]!=0
    out["value"]=dict(est_sum=float(z["early_gain"][use&mt].sum()),n=int((use&mt).sum()),
        realized_committed=float(z["projected"][use&mt].sum()),realized_replan=float(z["gain"][use&mt].sum()))
    for t,a in [("105",order//3),("111",order%3)]:
        choose=a>0
        flip=z["moved"+t]
        pos=z["mm"+t]
        mask=choose&use
        out[t]=dict(switch=grp(choose),response=grp(choose&flip),displaced=grp(choose&(pos>=150)),
          median_mm=float(np.median(pos[mask])) if mask.any() else None,
          auc=auc(z["p"+t][mask],flip[mask]) if mask.any() else None)
    return out

def main():
    rp=OUT/"report.json"
    report=read(rp)
    archive=[]
    for tag in ("fixed","noise"):
        d,z=inputs(tag,report)
        archive.append(audit(d,z))
        del d,z
    z=join(archive)
    report2=explain(z)
    g=report["paired"]["external"]["change"]["reserve_selective"]
    assert all(g[k]==report2["overall"][k] for k in ("n","plus","minus"))
    f=OUT/"actions.npz"
    np.savez_compressed(f,**z)
    save(OUT/"diagnosis.json",dict(source=digest(ROOT/"reserve_study.py"),report=digest(rp),archive=digest(f),**report2))
    print(report2["overall"],report2["value"])
if __name__=="__main__":main()
