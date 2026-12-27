"""Paired retrospective experiment. Predictions fixed to pre-102 information; no referee input."""
import json
from pathlib import Path
import numpy as np
from strategy_v2.reply294_worth import OUT,BASE,digest,read,select,value,compare
from strategy_v2.pulse_data import join
def path(z,p):
    a,b=[select(value(z[k+"_q"],z[k+"_draw"],prob),z[k+"_ready"]) for k,prob in (("mid",p),("end",np.repeat(p,3)))]
    return 3*a+b[np.arange(len(a))*3+a]
def run():
    scores=[];policies=[];sources={}
    for tag in ("fixed","noise"):
        def load(p):
            sources[p.relative_to(OUT).as_posix()]=digest(p)
            with np.load(p,allow_pickle=False) as f:return dict(f)
        pred=load(OUT/"draw"/(tag+".npz"))
        z=load(BASE/(tag+".npz"))
        d=load(OUT/tag/"outcomes.npz")
        plans=load(OUT/tag/"choices.npz")
        for k in ("board","role","side"):
            assert np.array_equal(pred[k],z[k]) and np.array_equal(d[k],z[k])
        n=len(d["side"])
        scores.append(d)
        m=dict(whole=path(z,np.full(n,.5)),prior=path(z,pred["p0"]),personal=path(z,pred["p"]))
        assert np.array_equal(m["whole"],plans["whole"])
        policies.append(m)
    table={}
    for tag,d,m in zip(("fixed","noise","combined"),scores+[join(scores)],policies+[join(policies)]):
        ix=d["role"]<8
        pairs=[("personal","whole"),("prior","whole"),("personal","prior")]
        table[tag]=compare(d,m,ix,pairs)
        table[tag]["p_buy"]={}
        for a,b in pairs:
            use=ix.copy()
            for v in m.values():use&=d["valid"][np.arange(len(ix)),v]
            def measure(v):return d["draw"][np.arange(len(ix)),m[v]]&use
            left,right=measure(a),measure(b)
            table[tag]["p_buy"][a+"_"+b]=[int((left&~right).sum()),int((~left&right).sum())]
    result=dict(sources=sources,table=table,method="Old whole action values + (P(gold win | tape, side) - .5) * estimated regulation draw probability difference. Post-hoc only, before independent confirmation. Prior = old aggregate. Predictions not refit on reply294.")
    p=BASE/"worth.json"
    if p.exists():assert result==read(p)
    else:p.write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
    print(json.dumps(table["combined"]["changes"]))
if __name__=="__main__":run()
