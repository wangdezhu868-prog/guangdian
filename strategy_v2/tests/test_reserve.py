"""Three-decision invariants: ordering, training-only targets, stale measurements, paired effects and static geometry."""
import numpy as np
import pytest
from strategy_v2.reserve_data import scores,in_goal,batch
from strategy_v2.reserve_arena import order
from strategy_v2.reserve_inputs import features,decide
from strategy_v2.reserve_metrics import primary,coast
from strategy_v2.reserve_play import combine
from strategy_v2.reserve_live import ReservePolicy

def example(n=2):
    # A red 5, a white 7, 30 other red pieces far from both goals.
    first=np.zeros((n,32,2),"f")+[1.5,1.]
    first[:,0,0]=.3
    final=np.repeat(first[:,None],10,axis=1)
    final[:,1,0,0]=.5
    final[:,1,1,0]=2.7
    v=np.ones((n,32),int)
    v[:,:2]=[5,7]
    c=np.ones_like(v)
    c[:,1]=2
    side=np.arange(n)%2
    z=scores(final,c,v,side)
    d=dict(board=np.arange(n)+411,role=np.zeros(n,int),color=c,value=v,side=side,score=z,ok=np.ones((n,10),bool),
            first_act=np.ones(n,int),risk=np.zeros((n,10,3)),points=(z[:,:,0]>z[:,:,1]).astype(float),final=final)
    for m,k in (("mid_",3),("",10)):
        prior=np.repeat(first[:,None],k,axis=1)
        d[m+"x"]=np.zeros((n,k,11,58),"f")
        d[m+"stage"]=np.zeros((n,k),int)
        d[m+"position"]=prior
        d[m+"tracks"]=np.zeros((n,k,32,9),"f")
        d[m+"ready"]=np.ones((n,k),bool)
        d[m+"info"]=np.zeros((n,k,7))
        d[m+"info"][:,:,2:4]=scores(prior,c,v,side)
        d[m+"cmd"]=np.zeros((n,k,40,2),"f")
        d[m+"act"]=np.broadcast_to(np.arange(k)%3,(n,k))
    return d

def test_order():
    for n in (1,5,2304):
        a,b=order(23000000,n)
        assert (a[0]==0).all()
        all_ids=np.concatenate([np.where(z==3,9,3*a[i]+z) for i,z in enumerate(b)])
        assert (np.sort(all_ids,axis=0)==np.arange(10)[:,None]).all()
        assert (order(23000000,n)[0]==a).all()

def test_strict_edges():
    xy=np.array([[.0335,1.],[.3665,1.],[.2,.7335],[.35,1.2665],[.16,.8],[2.7,1.],[2.9665,1.]])
    assert in_goal(xy,np.array([1,1,1,1,1,2,2])).tolist()==[0,0,0,0,1,1,0]

def test_scores_symmetry():
    d=example()
    x=batch(d)
    assert np.array_equal(x["score"][:,1],[[5,0,0,7],[0,7,5,0]])
    assert np.array_equal(x["returns"][:,1],[0,4])
    y=batch(d,True)
    assert np.array_equal(y["returns"][[0,3],1],[0,4])
    assert y["p"].shape==(6,32,14)
    assert (y["ids"][:3]==np.arange(9).reshape(3,3)).all()
    assert (y["h"][:,-1]==1).all()

def test_hidden_targets():
    d=example()
    a=batch(d)
    d["role"]+=7
    d["board"]+=242
    d["mid_cmd"][:,1,:,0]=.35
    d["final"][:,1]=d["final"][:,0]
    d["score"][:,1]=d["score"][:,0]
    d["points"][:,1]=d["points"][:,0]
    d["risk"]+=4
    b=batch(d)
    for k in ("x","p","h"):np.testing.assert_array_equal(a[k],b[k])
    for k in ("returns","risk","score","pair"):assert not np.array_equal(a[k],b[k])

def test_unreachable_branch():
    d=example()
    d["mid_act"]=np.zeros((2,3),int)
    z=batch(d,True)
    assert z["clean"].tolist()==[True,False,False]*2
    d["x"][:,0,:,2]=.8
    y=batch(d,True)
    assert (y["x"][[0,3],:,2]==.8).all() and not y["x"][[1,2,4,5]].any()

def test_observation_guard():
    x=np.zeros((2,11,58),"f")
    p=np.zeros((2,32,9),"f")
    z=np.zeros(2,int)
    p[0,0]=[200.,910.,0.,5.,.1,1.,0.,0.,0.]
    p[1,0]=[2800.,910.,1.,5.,.1,1.,0.,0.,0.]
    a,v,h=features(x,p,np.arange(2),z,z,z,False)
    np.testing.assert_array_equal(v[0],v[1])
    assert v[0,0,-1]==1 and not v[0,1:].any()
    for s in (z+1,z+3):
        with pytest.raises(ValueError):features(x,p,z,z,z,s,False)
    with pytest.raises(ValueError):features(x[:,:9],p,z,z,z,z,False)
    with pytest.raises(ValueError):features(x,p,z,z+10,z,z,False)
    x[0,0,0]=np.nan
    with pytest.raises(ValueError):features(x,p,z,z,z,z,False)

def test_replan_locality():
    request=np.array([2,3,8,1])
    legal=np.ones(12,bool)
    legal[8]=False
    take=np.zeros(12,int)
    take[[0,4,8,9]]=[1,2,1,1]
    assert combine(request,legal,take).tolist()==[1,5,6,1]
    assert combine(request,legal,take,True).tolist()==[2,3,6,1]
    mask=np.ones(12,bool);mask[[0,4,8,9]]=False
    take[mask]=2
    assert combine(request,legal,take).tolist()==[1,5,6,1]

def test_utility_and_risk():
    n=3
    f=np.array([True,False,True])
    r=np.zeros((n,9,5))
    r[:,:,2]=1
    r[:,8]=[0,0,.94,0,.06]
    y=[np.zeros((n,1)),None,r,np.zeros((n,9)),np.zeros((n,9,4)),np.zeros((n,9))]
    assert decide(y,f,False)[0].tolist()==[8,0,8]
    assert not decide(y,f,True)[0].any()
    assert not decide(y,f,False,"clear_only")[0].any()
    y[4][0,8,0]=.50
    y[5][2,8]=.1
    assert not decide(y,f,False)[0].any()
    assert decide(y,f,False,"plain")[0].tolist()==[8,0,0]
    assert decide(y,f,False,"raw")[0].tolist()==[8,0,8]

def test_clock_abstain():
    policy=object.__new__(ReservePolicy)
    policy.slots=[(q,np.zeros((1,58),"f")) for q in range(31) if q!=22][-11:]
    with pytest.raises(ValueError):policy._point(2,np.ones(1,bool))

def test_static_score_over_stop():
    d=example()
    d.update(at_stop=np.repeat(d["score"][:,:1],10,1),velocity=np.full_like(d["final"],.01),
        stop=np.repeat(d["final"][:,:1],10,1),settled=np.full((2,10),24005),speed=np.zeros((2,10)))
    info=coast(d,np.ones(2,bool))
    assert info["score_changed"]==info["result_changed"]==2
    assert info["go_in"]==info["go_out"]==2
    assert info["longest_s"]==pytest.approx(.025)

def test_main_pair_validity():
    d=example(8)
    z=np.zeros((8,10))
    d.update(valid=d["ok"],win=d["points"],lead=z,reg=z,draw=z,alert=z,warnings=z,at_stop=d["score"])
    d["alert"]=np.zeros((8,10),bool)
    d["alert"][0,1]=True
    d["alert"][2,0]=True
    d["valid"][0,4]=False
    d["valid"][1,1]=False
    plans=dict(selective=np.zeros(8,int),reserve=np.ones(8,int))
    result=primary(d,np.ones(8,bool),plans)
    assert result["n"]==7 and result["change"]["reserve_selective"]==dict(n=7,plus=3,minus=4,alarm_plus=1,alarm_minus=1)
    assert result["effect"]["reserve_selective_win"]["net"]==-1

def test_previous_controller_uses_original_channels(monkeypatch):
    import strategy_v2.reserve_play as play
    d=example()
    a,b=batch(d),batch(d,True)
    m=lambda n:(np.zeros((n,3,3,25)),np.zeros((n,3,3)),np.broadcast_to(np.eye(5)[2],(n,9,5)),
                np.zeros((n,9)),np.zeros((n,9,4)),np.zeros((n,9)))
    monkeypatch.setattr(play,"Predictor",lambda s:None)
    monkeypatch.setattr(play,"forecast",lambda mdl,s:m(len(s["x"])))
    monkeypatch.setattr(play,"tree",lambda s,key,path:np.zeros((len(s["x"]),53 if key=="mid" else 29)))
    q,info=play.play(None,np.zeros((2,171,58),"f"),np.array([1,2]),a,b)
    assert q["relay"].shape==(2,) and np.isin(q["relay"],[0,3,6]).all()
    assert not (q["no_delivery"]==6).any()
