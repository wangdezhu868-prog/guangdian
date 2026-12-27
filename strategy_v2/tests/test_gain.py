import torch
import numpy as np
from strategy_v2.tests.test_mind import sample
from strategy_v2.gain_plan import decide,MEMORY
from strategy_v2.feint_plan import step


def test_profiles_and_followup():
    data=sample(8)
    ref=[a.copy() for a in data]
    tx=[torch.tensor(a) for a in data]
    rng=np.random.default_rng(701)
    profile=np.arange(8,dtype=np.int32)%4
    mem=np.zeros((len(profile),MEMORY),np.float32)
    tm=torch.tensor(mem)
    for i in range(90):
        if i==7:
            for a in (data,ref,tx):
                a[4][:,0]=1760.
        t=21.+.15*i
        raw=step(np,profile*0+4,t,*ref)
        adv=rng.normal(0,.08,(len(profile),6,3,3)).astype(np.float32)
        unc=np.abs(adv)*.09
        portable=decide(np,profile,t,*data,adv,unc,mem)
        gpu=decide(torch,torch.tensor(profile),t,*tx,torch.tensor(adv),torch.tensor(unc),tm)
        for a,v in zip(portable,gpu):np.testing.assert_allclose(a,v.numpy(),atol=1e-6)
        control=(profile==0)|(profile==3)
        for a,v in zip(portable,raw):np.testing.assert_array_equal(a[control],v[control])
        np.testing.assert_allclose(data[-1][control],ref[-1][control])
        np.testing.assert_allclose(data[-1],tx[-1].numpy(),atol=1e-6)
        np.testing.assert_allclose(mem,tm.numpy(),atol=1e-6)


def test_no_trigger_until_real_response_and_stop_when_stale():
    d=sample(4)
    profile=np.array([1,2,2,2],np.int32)
    mem=np.zeros((4,MEMORY),np.float32)
    adv=np.zeros((4,6,3,3),np.float32)
    sd=adv.copy()
    adv[:,2,2,0]=.3
    d[4][2,4]=.45
    d[0][3,108]=1.
    decide(np,profile,12.,*d,adv,sd,mem)
    np.testing.assert_array_equal(mem[:,4],[0,1,0,0])
    assert d[-1][1,0]==1
    decide(np,profile,12.9,*d,adv,sd,mem)
    assert not mem[:,2].any()
    d[3][1,0]=1500.
    d[4][1,0]=1850.
    adv[:,4,2,0]=.2
    decide(np,profile,13.2,*d,adv,sd,mem)
    assert mem[1,2]==1 and mem[1,3]==1 and d[-1][1,0]==6


def test_rejected_attack_waits_for_forecast_window():
    d=sample(1)
    mem=np.zeros((1,MEMORY),np.float32)
    adv=np.zeros((1,6,3,3),np.float32)
    adv[:,0,2,0]=.4
    for t in [23.,23.15,25.,27.7]:
        decide(np,np.ones(1,np.int32),t,*d,adv,adv*0.,mem)
    assert mem[0,1]==1 and mem[0,5]==1 and d[-1][0,0]==0
