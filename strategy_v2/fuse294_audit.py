"""CPU recount of outcome joins, paths, score signs, paired intervals and repeat agreement.
The compact archive omits raw MuJoCo frames. Manifest equality and physical score reconstruction are separate.
"""
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
from pathlib import Path
import numpy as np
from strategy_v2.pulse_data import digest,read,join,save
from strategy_v2.fuse294_metrics import MAIN,study,quality
from strategy_v2.fuse294_view_check import verify
OUT=Path(__file__).resolve().parent/"results/fuse294"

def recount():
    report=read(OUT/"report.json")
    assert report["seal"]==digest(OUT/"comparison.json")
    seal=read(OUT/"comparison.json")
    assert seal["protocol"]==digest(OUT/"design.json")
    design=read(OUT/"design.json")
    assert design["engine"]["guarded_version"]==1
    groups=[];records={}
    for tag in ("fixed","noise"):
        meta=read(OUT/tag/"results.json")
        assert meta["seal"]==report["seal"] and digest(OUT/tag/"results.json")==report["sources"][tag]
        assert len(meta["proof"]["replay"])==17 and not any(meta["proof"]["replay"].values())
        assert not any(int(k)&8 for k in meta["proof"]["health"])
        parts=[]
        for k in ("choices","output","outcomes"):
            p=OUT/tag/(k+".npz")
            assert digest(p)==meta[k]
            with np.load(p,allow_pickle=False) as f:parts.append(dict(f))
        c,z,g=parts
        h=read(OUT/(tag+"_gold.json"))
        assert h["plan"]==seal["protocol"] and meta["proof"]["gold"]==digest(OUT/(tag+"_gold.json"))
        seed,dr,layouts=design["sets"][tag]
        assert h["seed"]==seed+800000 and h["dr"]==dr and h["n"]==layouts
        n=len(g["board"]);i=np.arange(n);ext=g["role"]<8
        assert np.array_equal(g["side"],i%2) and np.array_equal(g["role"],i//(2*layouts))
        assert np.array_equal(g["board"],seed+(i//2)%layouts)
        assert np.array_equal(g["gold"][ext],h["result"]["winner"])
        assert np.array_equal(g["gold_ok"][ext],h["result"]["valid"])
        assert np.all(g["gold_ok"][ext]) and not g["gold_ok"][~ext].any()
        for name,a in c.items():
            if name=="repeat":assert (a==9).all()
            else:
                assert ((0<=a)&(a<9)).all()
                assert (g["sequence"][i,a]==g["first"]*9+a).all()
        assert np.array_equal(3*z["mid_now"]+z["late_now"],c["fused"])
        assert np.array_equal(3*z["mid_now"]+np.where(z["late_ready"],z["mid_next"],0),c["commit"])
        good=g["valid"]
        sign=g["score"][:,:,0]-g["score"][:,:,1]
        assert np.array_equal(g["lead"],sign)
        win=(sign>0)|((sign==0)&ext[:,None]&(g["side"]==g["gold"])[:,None])
        assert np.array_equal(g["win"][good],win[good])
        assert np.array_equal(g["points"][good],.5+.5*np.sign(sign[good]))
        alarm=g["risk"].sum(-1)+((sign==0)&ext[:,None])*g["gold_fouls"].sum(-1)[:,None]
        assert np.array_equal(alarm[good],g["match_warnings"][good])
        assert np.array_equal(g["match_alert"][good],alarm[good]>0)
        for k in ("win","valid","lead","score","alert","points","match_alert","regular","sequence"):
            assert np.array_equal(g[k][:,0],g[k][:,9])
        records[tag]=dict(cases=n,valid_paths=int(good.sum()),valid_all=int(good.all(1).sum()),
             unresolved_golden=int((ext&(g["gold"]<0)).sum()),raw_comparison=meta["proof"]["replay"])
        groups.append(parts)
    c,z,g=[join(v) for v in zip(*groups)]
    q=study(g,c,True)
    assert q==report["stats"]
    for k in ("mid","late"):assert quality(z,k)==report["predictions"][k]
    passed=[k for k in MAIN if q[k]["criteria"] and all(
            read(OUT/t/"results.json")["stats"][k]["effects"][k+"_whole_win"]["net"]>=0 for t in records)]
    assert report["stable"] and passed==report["passed"]
    assert digest(OUT/"review.html")==read(OUT/"consequences.json")["sha"]
    result=dict(files=report["sources"],fixed_and_noise=records,checked=MAIN,passed=passed,examples=verify(OUT/"review.html"))
    return result
if __name__=="__main__":
    v=recount()
    p=OUT/"recount.json"
    if p.exists():assert read(p)==json.loads(json.dumps(v))
    else:save(p,v)
    print(json.dumps(v))
