"""Recount the compressed test evidence with no simulator and no GPU."""
import json
import numpy as np
from strategy_v2.reply294_trial import OUT,MODEL,LOCK,digest,read
from strategy_v2.pulse_data import join
from strategy_v2.reply294_metrics import quality,assess
def audit():
    result=read(OUT/"report.json")
    seal=OUT/"comparison.json"
    assert result["seal"]==digest(seal) and read(seal)["protocol"]==digest(LOCK)
    assert result["sample"]==digest(OUT/"example.npz")
    assert read(OUT/"review.json")["file"]==digest(OUT/"review.html")
    previous=set(read(MODEL/"data.json")["boards"])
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
        assert (p["reply"]==3*z["mid_chosen"]+z["late_chosen"]).all()
        assert (p["commit"]==3*z["mid_chosen"]+np.where(d["fresh"],z["opening"],0)).all()
        ok=d["valid"]
        assert np.array_equal((d["score"][...,0]-d["score"][...,1])[ok],d["lead"][ok])
        assert np.array_equal((d["warnings"]>0)[ok],d["alert"][ok])
        assert np.array_equal((d["lead"]==0)[ok],d["draw"][ok])
        assert np.array_equal((d["points"]==1)[ok],d["reg"][ok])
        assert np.array_equal((d["reg"]|(d["draw"]&(d["gold"]==d["side"])[:,None]))[ok],d["win"][ok])
        for k,a in p.items():
            assert (d["sequence"][i,a]==9*d["first"]+(a%9)).all(),k
    a,b,z=map(join,(vals,moves,out))
    stats=assess(a,b,True)
    assert stats==result["stats"]
    assert {k:quality(z,k) for k in ("mid","late")}==result["predictions"]
    return dict(external=stats["primary"]["n"],family=stats["family"]["n"],passed=stats["passed"],
                main=stats["primary"]["effects"]["reply_whole_win"],review=digest(OUT/"review.html"))
if __name__=="__main__":print(json.dumps(audit()))
