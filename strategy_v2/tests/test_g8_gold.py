"""G8 tests, all CPU and non-mutating with respect to original controllers."""
from types import SimpleNamespace
import numpy as np
import pytest
from strategy_v2.g8_check import run
from strategy_v2.g8_inputs import vision,decision,STEPS
from strategy_v2.g8_data import OUT,FT,N,T,load,data_one,physical_labels,audit,camera_frames,read,digest
from strategy_v2.g8_watch import Observer,install
from strategy_v2.g8_confirm_report import load as confirm
from strategy_v2.g8_live import GoldReadout


def test_archive():
    run()
    assert digest(OUT/"g8_cpu.zip")==read(OUT/"package.json")["sha256"]
    assert digest(OUT/"review.html")==read(OUT/"webtest.json")["sha256"]


def test_camera_mirror_only_and_sentinel():
    x=np.zeros((2,28),np.float32)
    x[:,0]=1400.
    tr=np.zeros((2,32,6))
    tr[:,0,:]=[[1219.5,1000.,0.,2.,.3,.7],[1780.5,1000.,1.,2.,.3,.7]]
    side=np.arange(2)
    q=vision(x,tr,side)
    np.testing.assert_allclose(q[0],q[1])
    assert q[0,28]==0. and q[0,32]==1.
    tr[:,0,4]=.8
    assert vision(x,tr,side)[0,32]==0.
    history=np.repeat(q[:,None],3,axis=1)
    features,mask,skill=decision(history,[[2.,1.,1.e4,0,2,1],[.9,1.,1.e4,2,2,0]])
    assert skill.tolist()==[2,0] and not mask[0,0] and mask[1,0]
    with pytest.raises(ValueError):
        decision(history[:,:2],np.zeros((2,6)))


def test_counterfactual_pose_never_a_feature():
    raw,_=audit("train_main")
    side=np.arange(N)%2
    x=camera_frames(raw,side)
    assert raw["contact"].any()
    for key in ("contact","colors","qpos","winner","score","gold_time"):
        raw[key].fill(0)
    raw["cmd"].fill(0.)
    np.testing.assert_array_equal(camera_frames(raw,side),x)


def test_no_future_leakage_in_policy():
    raw,_=audit("train_dr")
    side=np.arange(N)%2
    def collect():
        frames=camera_frames(raw,side)
        return decision(frames[:,:3],raw["state"][0])[0]
    before=collect()
    raw["tracks"][:,:,FT+1:]=0.
    raw["local"][:,:,FT+1:]=0.
    raw["skills"].fill(-1)
    np.testing.assert_array_equal(before,collect())


def test_identity_displacement_and_color():
    n=2
    q=np.zeros((4,n,T,100),np.float32)
    c=np.zeros((4,n,T,2,32),bool)
    colors=np.ones((n,32),int)
    colors[1]=2
    for i in (0,1):
        c[:,i,FT,i,0]=True
        c[:,i,FT-4,i,0]=True
        q[:,i,FT,4]=1.
        q[:,i,FT-4,4]=1.07 if i==0 else .93
    raw=dict(qpos=q,contact=c,colors=colors)
    labels,delta=physical_labels(raw,np.array([0,1]))
    assert labels[:,:,0,:].all()
    np.testing.assert_allclose(delta[:,:,0],70.,atol=.001)
    c[:,:,FT-4,:,0]=False
    c[:,:,FT-4,:,1]=True
    labels,_=physical_labels(raw,np.array([0,1]))
    assert labels[:,:,0,1].all() and not labels[:,:,0,2:].any()
    colors[1,0]=1
    labels,_=physical_labels(raw,np.array([0,1]))
    assert not labels[1,:,0,1].any()


def test_timing_and_input_errors():
    w=Observer()
    b=SimpleNamespace(exec_skill=0,exec_meta=np.zeros(6),best_aff=np.zeros((12,7)))
    args=[np.ones(7),np.zeros(8),np.zeros((32,9)),0,b,0,False]
    w.tick(12,1.8,*args)
    assert w.error=="missing_prefix"
    w.tick(0,0.,*args)
    w.tick(8,1.30,*args)
    assert w.error=="timing"
    w.tick(0,0.,*args)
    assert w.error is None and not w.readings
    with pytest.raises(ValueError):
        w.model.predict(20,np.full((3,40),np.nan),np.zeros(6))
    with pytest.raises(ValueError):
        w.model.predict(21,np.zeros((3,40)),np.zeros(6))


@pytest.mark.parametrize("team",["red","white"])
def test_original_ppo_unchanged(team):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    model=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    policy=PhaseLivePolicy(team,regular_model=model,golden_model=model)
    packet=dict(units="mm",frame="field",pieces=[dict(team=team,x=1050.,y=880.,value=3)])
    def trace():
        policy.reset(golden=True)
        output=[]
        for i in range(47):
            cmd=policy.command(packet,own_xy=(1500.,900.),elapsed_s=.15*i)
            output.append(tuple(cmd[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return output
    original=trace()
    w=install(policy)
    with pytest.raises(ValueError):
        install(policy)
    assert policy.regular.action_filter is None
    for _ in range(2):
        assert trace()==original
        assert w.error is None and tuple(w.readings)==STEPS
        assert "advice" in w.readings[20] and "advice" not in w.readings[24]
        assert w.last["seconds"]==6.6


def test_heldout_and_confirmed():
    from strategy_v2.g8_report import verify
    rec,tr=verify()
    a=load("test")
    b=confirm()
    sets=[set(g["board"]) for g in (tr,a,b)]
    assert all(len(s)==96 for s in sets)
    assert len(set.union(*sets))==288
    assert b["keep"].sum()==read(OUT/"confirm"/"report.json")["selected"]["n"]
    with np.load(OUT/"predictions.npz",allow_pickle=False) as y:
        s=GoldReadout()
        for i in range(0,len(a["frames"]),55):
            r=s.predict(20,a["frames"][i,:3],a["state"][i])
            assert (r["advice"]=="race")==bool(y["ask"][i])
