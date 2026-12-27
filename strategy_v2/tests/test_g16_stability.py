"""Synthetic checks of the independent replay audit. No GPU or blind inputs."""
import numpy as np
from strategy_v2.g16_stability import bitwise_diff,drift,events


def synthetic():
    n=3
    raw={"board":np.arange(n)}
    for k,late,shape in (("qpos","later_q",(100,)),("active","later_live",()),
                         ("cmd","later_cmd",(2,2)),("skills","later_skill",(2,))):
        for count,key in ((35,k),(27,late)):
            buf=np.zeros((4,n,count,*shape),np.float32)
            raw[key]=np.ones_like(buf,bool) if k=="active" else buf
    for key in ("settled_q","winner","gold_time","score","gold_mask","foul_counts","local","tracks","contact","pressure"):
        raw[key]=np.zeros((4,n,100 if key=="settled_q" else 1),np.float32)
    return raw


def test_signed_zero_distinct_only_in_bytes():
    a=np.array([[0.,1.],[-0.,1.]],np.float32)
    assert bitwise_diff(a).tolist()==[True,False]
    data=synthetic()
    data["cmd"][1,1,0,0,1]=-0.
    r=drift(data)
    assert not r["cmd"].any()
    assert r["physical_bits"].tolist()==[False,True,False]
    assert r["cmd_first"].tolist()==[-1,-1,-1]


def test_tick_mapping_and_live_only():
    data=synthetic()
    data["qpos"][1,0,13,0]=.01
    data["qpos"][1,1,14,6]=.1   # First disc's angle is not a position.
    data["later_q"][1,1,0,4]=.033
    data["later_q"][1,2,-1,9]=.2
    data["later_live"][1,2,-1]=False
    data["later_q"][0,2,-1,0]=1.
    data["later_cmd"][1,1,4,0,1]=1.
    q=drift(data)
    assert q["qpos_first"].tolist()==[25,26,100]
    assert q["cmd_first"].tolist()==[-1,56,-1]
    np.testing.assert_allclose(q["car_mm"],[10.,0.,0.],atol=1.e-5)
    np.testing.assert_allclose(q["disc_mm"],[0.,33.,0.],atol=1.e-5)


def test_auxiliary_pressure_is_separate():
    data=synthetic()
    data["pressure"][1,1,0]=1.e-5
    r=drift(data)
    assert not r["physical_bits"].any()
    assert r["recorded_bits"].tolist()==[False,True,False]
    assert r["pressure"].tolist()==[False,True,False]


def test_independent_score_own_color_and_both():
    d=synthetic()
    # Our first start is red and the second and third are white.
    d["side"]=np.array([0,1,1])
    d["colors"]=np.ones((3,32),int)
    d["colors"][:,1]=2
    d["values"]=np.ones((3,32),int)
    d["valid"]=np.ones((4,3),bool)
    d["foul_counts"]=np.zeros((4,3,2,3),int)
    d["settled_q"][:,[0,2],4:6]=[.2,1.]
    d["settled_q"][:,[1,2],7:9]=[2.8,1.]
    d["score"]=np.repeat([[[1,0],[0,1],[1,1]]],4,axis=0)
    d["gold_mask"]=np.tile([1,2,3],(4,1))
    d["gold_time"]=np.full((4,3),5.)
    d["winner"]=np.tile([0,1,-1],(4,1))
    wins,flags=events(d)
    assert wins[:,0].tolist()==[1,1,0]
    assert not flags.any()
