"""Measure signed displacement along the requested side, and its paired difference.
Only pre-command snapshots at t+2, t+4 with both worlds active enter summaries.
"""
import numpy as np
from strategy_v2.g19_run import OUT,TAGS,load,sha,put,read
def rows():
    events=[]
    for tag in TAGS:
        a=load(tag,"00",False)
        b=load(tag,"model",False)
        for i in np.flatnonzero(b["action"][:,0]==2):
            y=2*int(b["side"][i])+1
            start=b["qpos"][i,24,y]
            assert a["qpos"][i,24,y]==start
            x=b["cmd"][i,24:26,0]
            overridden=(x!=b["native"][i,0,:2]).any(1)
            if not overridden.any():raise ValueError("unexpected empty yield")
            sign=np.sign(float(b["obs"][i,9,24]))
            assert sign and (sign*x[overridden,1]>0).all()
            case=dict(domain=tag,board=int(b["board"][i]),role=int(b["role"][i]),side=int(b["side"][i]),
                   ticks=int(overridden.sum()),impulse=float(sign*x[:,1].astype(float).sum()*150),
                   prior_vy=float(sign*b["velocity"][i,24,y]*1000))
            for label,j in (("ms300",26),("ms600",28)):
                if a["active"][i,j] and b["active"][i,j]:
                    def measured(z):return float(sign*(float(z["qpos"][i,j,y])-float(start))*1000)
                    case[label]=dict(mm=measured(b),base=measured(a),extra=measured(b)-measured(a))
            from hardware_v3.brake_fit.reversal import measure
            q=b["qpos"][i,23:27,y-1:y+1].astype(float)*1000
            rows=np.column_stack((np.arange(-1,3)*150,q,np.ones(4)))
            m=measure(rows,"+y" if sign>0 else "-y",150)
            np.testing.assert_allclose(m["signed_mm_300"],case["ms300"]["mm"],atol=.00001)
            events.append(case)
    return events
def main():
    cases=rows()
    assert len(cases)==35
    result={}
    for tag in (*TAGS,"pooled"):
        valid=[r for r in cases if r["ticks"]==2 and abs(r["impulse"]-114)<.01 and (r["domain"]==tag or tag=="pooled")]
        group={}
        for label in ("ms300","ms600"):
            use=[r[label] for r in valid if label in r]
            if use:
                def q(k):return np.round(np.percentile([v[k] for v in use],[25,50,75]),2).tolist()
                group[label]=dict(n=len(use),mm=q("mm"),more=q("extra"),reverse=sum(v["mm"]<0 for v in use),
                                 lost=sum(v["extra"]<0 for v in use))
        group.update(boards=len({r["board"] for r in valid}),pulses=len(valid))
        result[tag]=group
    print(result)
    put(OUT/"displacement.json",dict(original=sha(OUT/"score.json"),summary=result,rows=cases))
if __name__=="__main__":main()
