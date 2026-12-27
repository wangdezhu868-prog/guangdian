"""Invariants shared by the GPU experiment and the portable movement controller."""
from pathlib import Path
import json
import numpy as np
import pytest
from strategy_v2.lanes_motion import steer,change_flank,pos,update,fresh
from strategy_v2.lanes_live import Lanes,to_mm
BASE=Path(__file__).resolve().parents[1]/"results"/"lanes"/"model"

def fixtures(n=2000):
    gen=np.random.default_rng(7253)
    xy=gen.uniform([160,160],[2840,1840],size=(n,2))
    r=np.clip(xy+gen.normal(size=xy.shape)*400,[147,147],[2853,1853])
    k=np.c_[r,gen.normal(size=r.shape)*520,np.zeros(n)]
    v=gen.uniform(-.43,.43,(n,2))
    return tuple(a.astype(np.float32) for a in (xy,k,v))

def test_zero_and_stale_no_extra_motion():
    me,k,v=fixtures()
    z,idc=steer(np,me,k,0*v)
    np.testing.assert_array_equal(z,0*v)
    assert not idc.any()
    for a in (.45,.46,10.,-.1):
        k[:,4]=a
        np.testing.assert_array_equal(steer(np,me,k,v)[0],v)
    k[:,4]=0.;k[:,0]=-1.
    assert not fresh(k).any()

def test_no_added_speed_or_output_mutation():
    inputs=fixtures()
    keep=[a.copy() for a in inputs]
    out,c=steer(np,*inputs)
    assert 0<(c>0).sum()<len(c) and c.min()==0 and c.max()<=6
    for a,b in zip(keep,inputs):np.testing.assert_array_equal(a,b)
    assert np.isfinite(out).all() and (np.linalg.norm(out,axis=1)<=np.linalg.norm(inputs[2],axis=1)+1.e-6).all()

def test_head_on_and_receding():
    me=np.array([[1000,1000],[1000,1000]],np.float32)
    k=np.array([[1410,1000,-200,0,0],[1410,1000,-200,0,0]],np.float32)
    v=np.array([[.65,0.],[-.65,0.]],np.float32)
    out,idx=steer(np,me,k,v)
    assert idx[0] and out[0,0]<v[0,0]
    assert idx[1]==0
    np.testing.assert_array_equal(v[1],out[1])

def test_cross_platform_math():
    import torch
    me,k,v=fixtures()
    a=steer(np,me,k,v)
    b=steer(torch,*map(torch.from_numpy,(me,k,v)))
    np.testing.assert_allclose(a[0],b[0].numpy(),atol=2.e-6)
    np.testing.assert_array_equal(a[1],b[1].numpy())

def test_update_near_observation_and_unknown():
    w=np.array([[.3,.7],[.5,.5]],np.float32)
    p=np.zeros((2,2,2,2),np.float32)
    p[:,1,:,0]=2.
    obs=np.array([[.05,.0],[1.,.7]],np.float32)
    q=update(np,w,p,obs)
    assert q[0,0]>.999
    np.testing.assert_allclose(q.sum(1),1.)
    np.testing.assert_array_equal(q[1],w[1])

def test_symmetric_path_and_opposite_flank():
    x=np.array([[1010.,1000.],[1990.,1000.]],np.float32)
    z=np.array([[1500.,1400.,0.,0.,0.]]*2,np.float32)
    s=np.array([0,1])
    weight=np.ones((2,1),np.float32)
    path=np.array([[[[1.735,.3],[2.2,.46]]]]*2,np.float32)
    cs=np.ones(2,np.float32)
    a,margin,_=change_flank(np,x,z,s,cs,weight,path,False)
    assert np.all(a==-1.) and min(margin)>.11 and np.isclose(*margin)
    z[:,4]=.6
    assert np.all(change_flank(np,x,z,s,cs,weight,path,False)[0]==cs)
    path[:,:,:,1]=0.
    z[:,4]=0.
    assert np.all(change_flank(np,x,z,s,cs,weight,path,False)[0]==cs)

def test_field_y_convention():
    x=np.array([[300.,550.],[2700.,550.]])
    lhs=pos(np,x,np.array([0,1]))
    np.testing.assert_allclose(lhs[0],lhs[1])
    for i in [0,1]:np.testing.assert_allclose(to_mm(lhs,i)[1.2],x[i])
    with pytest.raises(ValueError):to_mm(np.array([[0,0],[np.nan,0]]),True)

def test_network_shapes_and_prefix():
    net=Lanes(BASE)
    with np.load(BASE/"fixtures.npz",allow_pickle=False) as f:
        x=f["x"][:4]
        probs=net.predict(x)
        np.testing.assert_allclose(net.profile(x),probs[0],atol=2.e-6)
        for j in (21,51,101,151):
            np.testing.assert_allclose(net.profile(x[:,:j]).sum(1),1.,atol=2.e-6)
        for a in [x[:,1:],x.astype(float),np.full_like(x,np.inf)]:
            with pytest.raises(ValueError):net.predict(a)
        for a in probs:assert np.isfinite(a).all()
        assert (probs[2][...,0]<=2.854).all() and (probs[2][...,1]>=-.854).all()

def test_untampered_model_required(tmp_path):
    (tmp_path/"manifest.json").write_bytes((BASE/"manifest.json").read_bytes())
    (tmp_path/"lanes.onnx").write_bytes(b"bad model")
    with pytest.raises(ValueError):Lanes(tmp_path)
