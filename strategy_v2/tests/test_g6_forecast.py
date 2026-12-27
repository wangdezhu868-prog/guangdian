"""G6 firmware contracts and grouped same-state checks, CPU-only."""
from copy import deepcopy
import numpy as np
import pytest
from strategy_v2.g6_live import GoldTimeline,PATH,install,inference
from strategy_v2.g6_route import install_bench
from strategy_v2.g6_data import OUT,read,plan,digest
from strategy_v2.g6_check import check
from strategy_v2.g6_trial import TRIAL,SEEDS,LAYOUTS,trial_plan,report,validate


def test_sample_and_protocol():
    check()
    historical={s for rows in plan()["boards"].values() for s in rows}
    fresh={s+i for s in SEEDS.values() for i in range(LAYOUTS)}
    assert len(historical)==288 and len(fresh)==96 and historical.isdisjoint(fresh)
    assert trial_plan()["limit"]==.05
    assert read(OUT/"package.json")["sha256"]==digest(OUT/"g6_cpu.zip")


def test_prefix_only_and_errors():
    watch=GoldTimeline()
    x=np.asarray(read(OUT/"fixture.json")["frames"])
    got=inference(x,watch.weights)
    for j in range(1,4):
        corrupted=x.copy()
        corrupted[:,j:]*=-10.
        np.testing.assert_array_equal(inference(corrupted,watch.weights)[:,:j],got[:,:j])
    for bad in (np.zeros((2,19)),np.full((1,20),np.inf),np.zeros((0,20)),np.zeros((5,20))):
        with pytest.raises(ValueError):
            watch.predict(bad)
    args=[np.ones(7),np.zeros(8),np.zeros((32,9)),0,0,np.zeros(6)]
    assert watch.tick(26,3.9,*args) is None and watch.error=="missing_prefix"
    watch.tick(0,0.,*args)
    assert watch.tick(22,3.4,*args) is None and watch.error=="timing"
    watch.tick(0,0.,*args)
    watch.tick(22,3.3,*args)
    assert watch.tick(26,3.9,*args)["time_s"]==3.9
    assert watch.tick(40,6.,*args) is None and watch.error=="missing_prefix"


def test_invalid_model(tmp_path):
    invalid=tmp_path/"test.npz"
    src=dict(np.load(PATH,allow_pickle=False))
    src["temps"][2]=0.
    np.savez(invalid,**src)
    with pytest.raises(ValueError):
        GoldTimeline(invalid)


@pytest.mark.parametrize("team,sign",[("red",1),("white",-1)])
def test_unchanged_commands_and_opt_in(team,sign,monkeypatch):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    model=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    policy=PhaseLivePolicy(team,regular_model=model,golden_model=model)
    packet=dict(units="mm",frame="field",pieces=[dict(team=team,x=1500-250*sign,y=1000+150*sign,value=3)])
    def play():
        policy.reset(golden=True)
        sequence=[]
        for i in range(56):
            cmd=policy.command(packet,own_xy=(1500.,1000.+sign*180.),elapsed_s=i*.15)
            sequence.append(tuple(cmd[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return sequence
    prior=play()
    watch=install(policy)
    assert policy.regular.action_filter is None
    with pytest.raises(ValueError):
        install_bench(policy)
    for i in range(2):
        assert prior==play()
        assert set(watch.history)=={"3.90","5.10","6.00","7.95"} and watch.error is None
        assert "next" not in watch.last and "experimental_if_direct" not in watch.last
    policy.sprint.action_filter=None
    # Force a positive decision in this synthetic packet test only.
    monkeypatch.setattr("strategy_v2.g6_route.recommendation",lambda x,w:(np.array([True]),np.array([.15])))
    stats=install_bench(policy)
    changed=play()
    assert changed[:26]==prior[:26]
    assert stats["steps"]==16 and stats["released"] and stats["request"]
    assert changed[26:42]!=prior[26:42]


def test_cpu_trial_audit():
    if not all((TRIAL/(k+".json")).exists() for k in SEEDS):
        pytest.skip("Requires the archived CUDA trial")
    result=report()
    assert result["pooled"]["raw_pairs"]==960
    raw=read(TRIAL/"standard.json")
    for key in ("request","prefix","cmd","trace"):
        bad=deepcopy(raw)
        gate=bad["arms"]["gate"]
        if key=="request":
            bad["context"]["request"][0]=not bad["context"]["request"][0]
        elif key=="prefix":
            gate[key]="a"*64
        elif key=="cmd":
            gate[key][0][1][0]+=1.
        elif key=="trace":
            gate[key][0][0]=2
        with pytest.raises(ValueError):
            validate(bad,"standard")
