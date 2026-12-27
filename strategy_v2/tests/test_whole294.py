"""Causal path selection, settlement, local encoder and parity regression."""
from pathlib import Path
import numpy as np
import pytest
from strategy_v2.whole294_plan import Forecast,pick,gains
from strategy_v2.whole294_metrics import paths,domain,paired
from strategy_v2.whole294_live import describe
from strategy_v2.pulse_data import ROOT,digest,read
from strategy_v2.whole294_frames import NAMES

F=ROOT/"results/whole294/model"

def test_decision_equal_when_actions_coincide():
    arm=np.array([0,1,2,0,0])
    actions=np.array([0,0,2,6,3])
    p=paths(arm,actions,8-actions,actions%3,1+arm%2,{})
    assert p["read"].tolist()==[0,10,10,0,0]
    assert p["repeat"].tolist()==[9,19,19,9,9]
    assert p["no_first"].tolist()==[0,18,16,6,3]
    assert p["last_only"].tolist()==[0,12,11,0,0]
    assert p["whole"].tolist()==[0,0,2,6,3]

def test_group_invalid_unselected_does_not_drop_primary():
    n=8
    d=dict(board=25200000+np.arange(n),role=np.array([1,2,3,7,8,9,10,11]))
    for key in ("valid","win","points","reg","draw","lead","warnings","alert","all_alert","match_alert","match_warnings","coast","reversed","sequence"):
        d[key]=np.zeros((n,20),int)
    d["valid"]=np.ones((n,20),bool)
    d["valid"][0,8]=False
    d["valid"][3,0]=False
    d["win"][0,3]=1
    d["win"][1,10]=1
    d["win"][2,3]=1
    d["alert"][1,3]=1
    d["match_alert"][2,10]=1
    options={k:np.zeros(n,int) for k in NAMES}
    options["whole"][:]=3
    options["read"][:3]=10
    s=domain(d,options)
    assert s["external"]["n"]==3 and s["common"]["n"]==2
    assert s["family"]["n"]==4
    e=s["external"]["effects"]
    assert e["whole_read_win"]["net"]==1 and e["whole_read_alert"]["net"]==1
    assert e["whole_read_match_alert"]["net"]==-1

def test_strict_margin_and_freshness():
    assert pick(np.array([[.025,-1],[.0250001,-1],[.4,-1],[0,.5]]),np.array([1,1,0,1],bool)).tolist()==[0,1,0,2]
    with pytest.raises(ValueError):pick(np.array([[np.inf,.2]]),np.ones(1,bool))

def test_fixed_weights_and_branch_normalization():
    assert digest(F/"example.npz")==read(F/"forecast.json")["examples"]
    m=Forecast(F)
    with np.load(F/"example.npz",allow_pickle=False) as z:
        x,p,h=[z[k] for k in ("x","p","h")]
        for late in (0,1):
            use=h[:,-1]==late
            assert use.any()
            y,t,q=m.run(x[use],p[use,::-1],h[use],late)
            for key,v in y.items():np.testing.assert_allclose(z[key][use],v,atol=5.e-5)
            np.testing.assert_allclose(q["blend"],.5*(q["forest"]+q["response"]))
            assert t.shape[1]==23
            info=describe(y)
            for k in ("clear","deliver"):
                assert len(info[k]["direction"])==3
                assert info[k]["joint_change_and_ge150_3s"]<=info[k]["location_difference_ge150_3s"]
                assert info[k]["joint_change_and_ge150_3s"]<=info[k]["change"][1]+1.e-6
        with pytest.raises(ValueError):m.run(x,p,h,False)

def test_label_value():
    np.testing.assert_allclose(gains(np.eye(5)),[-1,-.5,0,.5,1])
