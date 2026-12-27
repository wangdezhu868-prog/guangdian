"""Read-only diagnostic contract. The first test runs with only NumPy and JSON."""
import json
from pathlib import Path
import numpy as np
import pytest
from strategy_v2.g5_watch import GoldWatch,DEFAULT,install


def test_published_sample():
    watch=GoldWatch()
    rows=json.loads(DEFAULT.with_name("watch_sample.json").read_text(encoding="utf8"))
    assert [r["seconds"] for r in rows]==[5.1,6.]
    for r in rows:
        y=watch.predict(r["seconds"],r["features"])
        assert y["time_s"]==r["seconds"] and y["horizon_s"]==7.95
        pred=[y[k] for k in ("own_first","rival_first","unresolved")]
        np.testing.assert_allclose(pred,r["probabilities"],rtol=0.,atol=1e-10)
        np.testing.assert_allclose(sum(pred),1.,rtol=0.,atol=1e-10)


def test_bad_input():
    watch=GoldWatch()
    for seconds,features in ((4.,np.zeros(20)),(6.,np.zeros(19)),(5.1,np.full(20,np.inf))):
        with pytest.raises(ValueError):
            watch.predict(seconds,features)


@pytest.mark.parametrize("key",["scale","features","classes","coef"])
def test_corrupt_parameters(tmp_path,key):
    data=json.loads(DEFAULT.read_text(encoding="utf8"))
    model=data["models"]["5.10"]["full"]
    if key=="scale":
        model[key][1]=0.
    elif key=="coef":
        model[key].pop()
    else:
        data[key].reverse()
    file=tmp_path/"bad.json"
    file.write_text(json.dumps(data),encoding="utf8")
    with pytest.raises(ValueError):
        GoldWatch(file)


def test_missing_clock_and_stale_history():
    watch=GoldWatch()
    args=[np.ones(7),np.zeros(8),np.zeros((32,9)),0,0,np.zeros(6)]
    assert watch.tick(34,5.10,*args) is None
    assert watch.last is None and watch.error=="missing_pose"
    assert watch.tick(30,4.6,*args) is None and watch.error=="timing"
    watch.tick(36,5.4,*args)
    assert watch.tick(40,6.,*args)["time_s"]==6.
    assert list(watch.history)==["6.00"]
    watch.tick(0,0.,*args)
    assert not watch.history and watch.last is None and watch.error is None


@pytest.mark.parametrize("team,sign",[("red",1),("white",-1)])
def test_default_policy_commands_unchanged(team,sign):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    model=str(DEFAULT.parents[1]/"ppo_generalist"/"policy_best.onnx")
    bot=PhaseLivePolicy(team,regular_model=model,golden_model=model)
    piece=dict(team=team,x=1500-250*sign,y=1000+150*sign,value=3)
    packet=dict(units="mm",frame="field",pieces=[piece])
    def run():
        bot.reset(golden=True)
        result=[]
        for i in range(44):
            x=1500+sign*(-1000+40*min(i,32))
            command=bot.command(packet,own_xy=(x,1000.+sign*180.),elapsed_s=i*.15)
            result.append(tuple(command[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return result
    before=run()
    watch=install(bot)
    assert bot.regular.action_filter is None
    with pytest.raises(ValueError):
        install(bot)
    for _ in range(2):
        assert before==run()
        assert set(watch.history)=={"5.10","6.00"} and watch.error is None
        assert watch.last==watch.history["6.00"]
        assert bot.command({},own_xy=(1500.,1000.),elapsed_s=60.)["action"]=="stop"
