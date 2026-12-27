"""G16 NumPy-only acceptance. Does not start CUDA or install a patch."""
import sys
import numpy as np
import pytest

from strategy_v2.g16_live import Driver,choose,OUT,MARGIN
from strategy_v2.g16_run import patch_meta,SEED,LAYOUTS,read,digest
from strategy_v2.g16_eval import delta


def test_patch_inspection_does_not_import_engine():
    assert patch_meta("")==dict(entry=None,sha256=None)
    old=set(sys.modules)
    h=patch_meta("strategy_v2.g16_live:Driver")
    assert h["sha256"]==digest(OUT.parents[1]/"g16_live.py")
    with pytest.raises(ValueError):
        patch_meta("other.module:function")
    assert not ({"torch","warp","mujoco_warp"}&(set(sys.modules)-old))


def test_strict_boundary_and_guard():
    heads=np.zeros((5,8))
    heads[:,0]=[MARGIN,.1,.1,.2,.1]
    heads[:,2]=[0.,.001,-.0001,0.,0.]
    legal=np.array([1,1,0,1,1],bool)
    assert choose(heads,legal).tolist()==[0,0,0,2,2]
    assert choose(heads,legal,"no_risk_gate").tolist()==[0,2,0,2,2]
    assert choose(heads,legal,"mean").tolist()==[0]*5
    heads[0,1]=np.nan
    with pytest.raises(ValueError):
        choose(heads,legal)


def test_pass_inherits_both_references():
    w=np.array([[0,1,1,1],[1,0,0,1],[0,1,1,1],[0,0,1,0]],float)
    x,r=delta(dict(win=w,risk=1-w),np.array([0,2,2,2]))
    assert x.tolist()==[[0,0],[-1,0],[1,0],[1,1]]
    assert x.min(1).sum()==0 and x.sum(0).min()==1
    np.testing.assert_equal(r,-x)


def test_oof_aggregation():
    m=read(OUT/"fit.json")
    assert set(m["boards"]).isdisjoint(range(SEED,SEED+LAYOUTS))
    with np.load(OUT/"oof.npz",allow_pickle=False) as d:
        assert d["legal"].shape==(4800,)
        assert len(set(d["board"]))==192
        for key in ("robust","mean","no_risk_gate","no_path"):
            v=m["development"][key]["all"]
            a=d[key]
            x,r=delta(d,a)
            assert (a==2).sum()==v["requests"]
            assert np.sum(x.min(1))==v["lower"]
            assert np.sum(r.max(1))==v["upper_risk"]
            assert np.all(d["legal"][a==2])


def test_one_shot_prefix():
    path=OUT.parent/"g15"/"main_A.npz"
    m=Driver()
    with np.load(path,allow_pickle=False) as z:
        args=z["local"][0,0,3:9],z["tracks"][0,0,3:9],z["cmd"][0,0,3:8,0],0,z["state"][0,0,0]
    with pytest.raises(ValueError):
        m.advise(24,*args)
    first=m.advise(20,*args)
    assert first["skill"] in (None,0,2,10)
    with pytest.raises(ValueError):
        m.advise(20,*args)
    m.reset()
    assert first==m.advise(20,*args)
