"""Sensitivity to a common conditional probability of winning a regulation draw.
Retrospective diagnostic. No counterfactual success probability is passed to the car.
"""
import json
from pathlib import Path
import numpy as np
from strategy_v2.end_release_report import provenance,domain,OUT,digest,read,boot

def analyze(z):
    keep=z["eligible"]&z["valid"].all(0)
    def diff(x):
        a,b,c,d=x.astype(float)
        return np.stack([b-(a+d)/2,c-(a+d)/2,b-c],1)
    reg,extra=diff(z["reg"]),diff(z["gold"])
    n=int(keep.sum())
    tab=keep[:,None]*np.column_stack([np.ones(len(keep)),reg,extra])
    totals=tab.sum(0)
    assert totals[0]==n>0
    samples=boot(z["board"],tab)
    out={"pairs":n,"state":{}}
    for j,k in enumerate(("probe","direct","probe_minus_direct")):
        delta,more=totals[1+j],totals[4+j]
        check={}
        for p in (0,.25,.4,.5,.6,.75,1):
            est=100*(delta+p*more)/n
            v=100*(samples[:,1+j]+p*samples[:,4+j])/np.maximum(1,samples[:,0])
            check[str(p)]={"pp":est,"ci":np.percentile(v,[2.5,97.5]).tolist()}
        out[k]=dict(regular_delta=delta,draw_delta=more,zero=(-delta/more if more else None),sweep=check)
    for status,name in enumerate(["trailing","tied","leading"],-1):
        mask=keep&(np.sign(z["real"])==status)
        out["state"][name]=dict(n=int(mask.sum()),wins=z["win"][:,mask].sum(1).tolist(),
                                  risk=z["risk"][:,mask].sum(1).tolist())
    assert sum(x["n"] for x in out["state"].values())==n
    return out

def main():
    s=provenance()
    path=OUT/"release.json"
    observed=read(path)
    assert observed["plan"]==digest(OUT/"release_plan.json")
    report=dict(arms=s["arms"],source=digest(path),script=digest(Path(__file__)),
        scope="Post hoc. A common win probability q is imposed on all draws in a group. "
        "Delta wins = regular_delta + draw_delta * q. Outside [0,1] the zero has no operational meaning. "
        "The score at 102s is for audit only. Bootstrap clusters whole boards within domain.")
    runs=[]
    for key in s["sets"]:
        z,meta=domain(key,s)
        assert meta["source"]==observed[key]["source"]
        runs.append(z)
        report[key]=analyze(z)
    report["both"]=analyze({k:np.concatenate([z[k] for z in runs],axis=-1) for k in runs[0]})
    for key in [*s["sets"],"both"]:
        a=observed[key]["primary"]
        item=report[key]
        assert item["pairs"]==a["n"]
        for key1,key2 in [("probe","probe"),("direct","direct"),("probe_minus_direct","probe_direct")]:
            assert item[key1]["regular_delta"]==a["effect"][key2+"_reg"]["net"]
            assert item[key1]["draw_delta"]==a["effect"][key2+"_gold"]["net"]
        print(key,item["probe"]["zero"],item["probe"]["sweep"]["0.5"])
    (OUT/"break_even.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")

if __name__=="__main__":main()
