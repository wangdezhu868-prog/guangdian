"""Pure CPU checks for mirrored intervention slots and the portable ONNX adapter."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from strategy_v2.tests.test_g3_lane import fixture
from strategy_v2.g4_lane import install
from strategy_v2.g4_report import OUT


def test_no_intervention_on_opponent_or_ppo(monkeypatch):
    from strategy_v2 import g4_eval as e
    monkeypatch.setattr(e.wp,"to_torch",lambda x:x)
    monkeypatch.setattr(e.torch.cuda,"synchronize",lambda:None)
    arms=["ppo","lane","progress"]
    n=len(arms)*len(e.RIVALS_)*2
    def zero(*shape,dtype=torch.float32):
        return torch.zeros(n,2,*shape,dtype=dtype)
    b=SimpleNamespace(best_aff=zero(12,6),best_route=zero(12,12),best_pphase=zero(12,dtype=torch.int32),
                      exec_meta=zero(6),exec_phase=zero(dtype=torch.int32),exec_skill=zero(dtype=torch.int32))
    car,kin,tr,_,_=fixture()
    tr=torch.tensor(tr)[None].repeat(n,1,1,1)
    r=SimpleNamespace(device="cpu",skills=b,belief=SimpleNamespace(tracks=tr),
                      arena=SimpleNamespace(_controls=0,dr_params=torch.zeros(n,6)))
    ch=zero(dtype=torch.int32)
    sw=ch.clone()
    def capture(*args):
        slots=torch.arange(n//3,n)
        assert (ch[slots,slots%2]==10).all() and (sw[slots,slots%2]==1).all()
        assert (ch[slots,1-slots%2]==0).all() and (sw[slots,1-slots%2]==0).all()
        assert not ch[:n//3].any() and not sw[:n//3].any()
        assert (b.best_route[slots,slots%2,10].abs()>0).all()
    b.execute=capture
    def replay(seeds,pairs,golden,lidar_opponent,dr_config,dr_seed):
        assert golden and dr_config is None and set(seeds)=={103}
        assert all(pairs[t]==pairs[t+1][::-1] for t in range(0,n,2))
        assert not np.any(lidar_opponent)
        r.arena._lidar_mask=torch.tensor(lidar_opponent)
        b.execute(torch.tensor(car)[None].repeat(n,1,1),torch.tensor(kin)[None].repeat(n,1,1),
                  None,torch.ones(n),None,ch,sw,None)
        return dict(winner=np.zeros(n),gold_time=np.ones(n),valid=np.ones(n),health=np.zeros(n),
                    score=np.zeros((n,2)),foul_counts=np.zeros((n,2,3)))
    r._run_period=replay
    data=e.trial(r,1,"standard",103,903,arms)
    assert data["max_phase"]==[1]*(2*n//3)
    assert b.execute is capture


@pytest.mark.parametrize("sign,team",[(1,"red"),(-1,"white")])
def test_live_onnx_gold_stall_restart_and_buzzer(sign,team):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    result=OUT.parent
    onnx=result/"ppo_generalist"/"policy_best.onnx"
    assert onnx.exists()
    bot=PhaseLivePolicy(team,regular_model=str(onnx),golden_model=str(onnx))
    s=install(bot,"progress")
    assert bot.regular.action_filter is None and bot.sprint.opponent_source=="camera"
    piece=dict(team=team,x=1500-250*sign,y=1000+150*sign,value=3)
    packet=dict(units="mm",frame="field",pieces=[piece])
    for _ in range(2):
        bot.reset(golden=True)
        for i in range(10):
            # Synthetic local observations for checking the transition,
            # deliberately keep position fixed after reaching the strip.
            x,y=[(-1300.,800.),(85.,495.),(85.,170.)][min(i,2)]
            r=bot.command(packet,own_xy=(1500+sign*x,1000+sign*y),elapsed_s=.15*i)
            assert np.hypot(r["vx_m_s"],r["vy_m_s"])<=.651
            if i==0:
                assert s[0,0]==1 and s[0,3]==1 and r["vx_m_s"]*sign>0.
        assert s[0,0]==4 and s[0,9]==1
        assert bot.command({},own_xy=(1500.,1000.),elapsed_s=60.)["action"]=="stop"
