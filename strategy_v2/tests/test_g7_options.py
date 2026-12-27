"""Gold G7, no GPU dependency."""
import numpy as np
import pytest
from strategy_v2.g7_options import FORK,local,target,HISTORY,FEATURES,decision_input
from strategy_v2.g7_data import OUT,load,commands,read
from strategy_v2.g7_live import G7Diagnostic,load_params,predict,split_response
from strategy_v2.g7_watch import Observer,install


def test_mirrored_features_and_duration():
    side=np.array([0,1])
    car=np.array([[1250.,970.],[1750.,970.]],np.float32)
    kin=np.array([[900.,1050.,0.,0.,.3],[2100.,1050.,0.,0.,.3]])
    tr=np.zeros((2,32,8))
    tr[:,0,:6]=[[980.,740.,0.,0.,.15,.8],[2020.,740.,1.,0.,.15,.8]]
    prev=car+np.array([[50.,-10.],[-50.,-10.]])
    x=local(car,kin,tr,side,prev,np.zeros(2),np.zeros((2,6)))
    np.testing.assert_allclose(x[0],x[1])
    assert x[0,26]==1 and x[0,25]==-230.
    for name,steps in (("ppo",0),("repeat",0),("escape",2),("relane",8)):
        for j in range(10):
            on,release,tx,ty=target(name,FORK+j,x,car,side)
            assert (on==(j<steps)).all() and (release==bool(steps and j==steps)).all()
            assert tx.sum()==3000.
            if name=="relane" and j>=3:
                assert tx[0]<car[0,0]
    x[:,0]=390.
    assert not target("escape",FORK,x,car,side)[0].any()


def test_command_axis():
    v=np.array([[[[-.5,.15],[.02,.01],[.2,-.55]],[[.50,.1],[.04,.01],[.20,-.55]]]])
    np.testing.assert_array_equal(commands(v,np.arange(2)),[[[1,0,3],[1,0,3]]])


def test_timing_and_prefix():
    for shape in [(3,28),(1,4,28),(1,3,27)]:
        with pytest.raises(ValueError):
            decision_input(np.zeros(shape))
    if not (OUT/"fit.json").exists():
        pytest.skip("Requires archived model")
    watch=Observer()
    args=[np.ones(7),np.zeros(8),np.zeros((32,9)),0,0,np.zeros(6)]
    watch.tick(26,3.90,*args)
    assert watch.error=="missing_prefix"
    watch.tick(0,0.,*args)
    watch.tick(22,3.65,*args)
    assert watch.error=="timing"
    watch.tick(0,0.,*args)
    for i in (22,26,30,34):
        watch.tick(i,.15*i,*args)
    assert not watch.error and not watch.last["eligible"]
    assert watch.last["research_choice"]=="ppo"


@pytest.mark.parametrize("team",["red","white"])
def test_camera_ppo_commands_unchanged(team):
    if not (OUT/"fit.json").exists():
        pytest.skip("Requires archived model")
    from strategy_v2.portable_runtime import PhaseLivePolicy
    p=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    bot=PhaseLivePolicy(team,regular_model=p,golden_model=p)
    packet=dict(units="mm",frame="field",pieces=[dict(team=team,x=1050.,y=880.,value=3)])
    def play():
        bot.reset(golden=True)
        trace=[]
        for i in range(49):
            cmd=bot.command(packet,own_xy=(1500.,900.),elapsed_s=.15*i)
            trace.append(tuple(cmd[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return trace
    prior=play()
    watch=install(bot)
    with pytest.raises(ValueError):
        install(bot)
    assert bot.regular.action_filter is None
    for _ in range(2):
        assert play()==prior
        assert watch.error is None and watch.last["eligible"]
        assert set(watch.last["by_action"])=={"ppo","repeat","escape","relane"}
        q=watch.last["by_action"]["relane"]["5.70"]["vs_ppo"]
        np.testing.assert_allclose(sum(q.values()),1.,atol=2.e-6)


def test_holdout_frozen():
    if not (OUT/"report.json").exists():
        pytest.skip("Requires locked trial")
    from strategy_v2.g7_report import main
    result=main()
    a,b=load("train"),load("test")
    assert set(a["board"]).isdisjoint(set(b["board"]))
    assert result["policy"]["selected"]["n"]==b["keep"].sum()
    idx=np.flatnonzero(b["eligible"])[:15]
    q,r=split_response(predict(b["x"][idx],load_params("response")))
    np.testing.assert_allclose(q.sum(-1),1.,atol=2.e-6)
    np.testing.assert_allclose(r.sum(-1),1.,atol=2.e-6)
    with np.load(OUT/"predictions.npz") as source:
        live=G7Diagnostic()
        for i in idx:
            assert live.predict(b["frames"][i])["research_choice"]==("ppo","repeat","escape","relane")[source["action"][i]]
