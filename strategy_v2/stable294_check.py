"""Recount the compressed test evidence with no simulator and no GPU."""
import json
import numpy as np
from strategy_v2.stable294_trial import OUT,MODEL,LOCK,digest,read,ROOT
from strategy_v2.pulse_data import join
from strategy_v2.stable294_metrics import quality,study,MAIN
def audit():
    result=read(OUT/"report.json")
    seal=OUT/"comparison.json"
    assert result["seal"]==digest(seal) and read(seal)["protocol"]==digest(LOCK)
    assert result["sample"]==digest(OUT/"sample.npz")
    for key,sha in read(seal)["nets"].items():
        assert digest(MODEL/(key+".json"))==sha and digest(MODEL/(key+".onnx"))==read(MODEL/(key+".json"))["onnx"]
    for k,sha in read(seal)["source"].items():assert digest(ROOT/(k+".py"))==sha
    previous=set(read(MODEL/"fit.json")["boards"])
    stable=True
    vals=[];moves=[];out=[]
    for tag in ("fixed","noise"):
        st=OUT/tag
        assert result["sources"][tag]==digest(st/"results.json")
        r=read(st/"results.json")
        assert r["seal"]==digest(seal) and r["proof"]["sample"]==read(st/"manifest.json")["sha"]
        for dst,k in ((vals,"outcomes"),(moves,"choices"),(out,"output")):
            f=st/(k+".npz")
            assert digest(f)==r[k]
            with np.load(f,allow_pickle=False) as z:dst.append(dict(z))
        d=vals[-1];p=moves[-1];z=out[-1];i=np.arange(len(d["side"]))
        assert not previous.intersection(d["board"])
        previous.update(d["board"])
        assert (p["safe_net"]==3*z["mid_selected"]+z["late_selected"]).all()
        assert (p["no_revision"]==3*z["mid_selected"]+np.where(d["fresh"],z["opening"],0)).all()
        assert set(p)==set(read(seal)["methods"])
        assert np.array_equal(p["repeat"],np.full(len(i),9))
        assert np.array_equal(p["selective"],np.zeros(len(i)))
        assert result["replay"][tag]==r["proof"]["replay"]
        stable &= not any(r["proof"]["replay"].values())
        if stable:
            for key in ("score","win","alert","valid","reg","draw","regular","risk"):
                assert np.array_equal(d[key][:,0],d[key][:,9]),key
        ok=d["valid"]
        assert np.array_equal((d["score"][...,0]-d["score"][...,1])[ok],d["lead"][ok])
        assert np.array_equal((d["warnings"]>0)[ok],d["alert"][ok])
        assert np.array_equal((d["lead"]==0)[ok],d["draw"][ok])
        assert np.array_equal((d["points"]==1)[ok],d["reg"][ok])
        assert np.array_equal((d["reg"]|(d["draw"]&(d["gold"]==d["side"])[:,None]))[ok],d["win"][ok])
        for k,a in p.items():
            assert (d["sequence"][i,a]==9*d["first"]+(a%9)).all(),k
    a,b,z=map(join,(vals,moves,out))
    stats=study(a,b,True)
    assert stats==result["stats"] and result["stable"]==stable
    assert result["passed"]==[k for k in MAIN if stable and stats[k]["criteria"]]
    assert {k:quality(z,k) for k in ("mid","late")}==result["predictions"]
    return dict(paired={k:stats[k]["n"] for k in MAIN},passed=result["passed"],replay=stable,
                wins={k:stats[k]["effects"][k+"_whole_win"] for k in MAIN})
if __name__=="__main__":print(json.dumps(audit()))
