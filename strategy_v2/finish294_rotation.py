"""Sensitivity only. Exact average over all available PPO rematch boards per domain, role and side.
The 24x24 cyclic schedules are dependent re-pairings, not 576 independent trials.
"""
from pathlib import Path
import json
import numpy as np
from strategy_v2.finish294_recheck import domain,comparison,DEFAULT,load,sha
def run():
    file=DEFAULT/"evidence.npz"
    assert sha(file)=="a4cf972324ae703610a7f8b88de64f345b8920ee656d1dcc85ea42e224d5e207"
    report=load(DEFAULT/"summary.json")
    with np.load(file) as src:z=dict(src)
    ids=[];totals=[];flags=[];pairs=[];primary=[];raw=[]
    for tag in ("fixed","noise"):
        d=domain(z,tag,report["proof"][tag])
        m=d["valid"].all(1)&d["external"]
        ids.append(d["board"][m])
        assert z[tag+"_g_valid"].all()
        i=np.flatnonzero(m)
        team=i%2
        lead=d["reg_win"][m,:3]
        draw=d["reg_tie"][m,:3]
        alert=d["reg_alert"][m,:3]
        gold=z[tag+"_g_winner"]
        warning=z[tag+"_g_foul_counts"]
        plays=[];risks=[]
        for k in range(24):
            u=48*(i//48)+2*((i//2+k)%24)+team
            assert (i//48==u//48).all() and (i%2==u%2).all()
            w=lead|(draw&(gold[u]==team)[:,None])
            a=alert|(draw&(warning[u,team].sum(1)>0)[:,None])
            if k==0:
                np.testing.assert_array_equal(w,d["win"][m,:3])
                np.testing.assert_array_equal(a,d["alert"][m,:3])
            plays.append(w);risks.append(a)
        plays=np.array(plays);risks=np.array(risks)
        totals.append(plays.sum(1));flags.append(risks.sum(1))
        pairs.append(plays.mean(0))
        raw.append(lead);primary.append(plays[0])
    def sums(v):return (v[0][:,None,:]+v[1][None,:,:]).reshape(-1,3)
    w=sums(totals);f=sums(flags)
    unit=np.concatenate(pairs)
    original=np.concatenate(primary).astype(int)
    reg=np.concatenate(raw).astype(int)
    res={}
    for j,k in enumerate(("cart36","blind36"),1):
        y=w[:,j]-w[:,0]
        z=f[:,j]-f[:,0]
        orig=original[:,j]-original[:,0]
        r=reg[:,j]-reg[:,0]
        assert y[0]==orig.sum() and z[0]==report["primary"]["arms"][k]["alerts"]-report["primary"]["arms"]["whole"]["alerts"]
        result=comparison(ids,unit[:,j]-unit[:,0])
        res[k]=dict(actual=int(y[0]),regular=int(r.sum()),gold=int((orig-r).sum()),
              equally_weighted=unit.sum(0)[[0,j]].tolist(),conditional=result,expected_gain=float(y.mean()),
              min=int(y.min()),max=int(y.max()),negative=int((y<0).sum()),equal=int((y==0).sum()),
              positive=int((y>0).sum()),alerts_mean=float(z.mean()),alerts_more=int((z>0).sum()),
              as_good_as_actual=int((y>=y[0]).sum()))
        np.testing.assert_allclose(y.mean(),(unit[:,j]-unit[:,0]).sum(),atol=1.e-8)
    return dict(sha=sha(file),test="post hoc conditioning on observed gold pool; rotations are dependent, no p-value",n=len(unit),schedules=576,**res)
if __name__=="__main__":
    ans=run()
    path=DEFAULT/"sensitivity.json"
    if not path.exists():path.write_text(json.dumps(ans,indent=2),encoding="utf8")
    else:
        prev=load(path)
        for k in ("cart36","blind36"):
            for key,v in ans[k].items():
                if isinstance(v,dict):
                    for name,item in v.items():np.testing.assert_allclose(prev[k][key][name],item,atol=1.e-9)
                else:np.testing.assert_allclose(prev[k][key],v,atol=1.e-9)
    print(ans)
