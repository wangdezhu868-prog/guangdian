"""Offline contract tests, no motors or model checkouts."""
import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from hardware_v3.electronics.chassis_link import tx,body_velocity
from strategy_v2.mini_motion import translated,apply_motion
from strategy_v2.mini_score import combine, report, ARMS, stages, summarize


@pytest.mark.parametrize("budget",[.30,.65])
def test_wire(budget):
    # Integral headings cover front, rear, side. Headings enter in radians.
    values=np.random.default_rng(4574).uniform(-.52,.52,(500,2)).astype("f")
    result,invalid=translated(torch.tensor(values),budget)
    assert not invalid.any()
    for yaw in (0.,math.pi/2,math.pi,-math.pi/2):
        c,s=round(math.cos(yaw)),round(math.sin(yaw))
        for (x,y),out in zip(values.tolist(),result.tolist()):
            b=tx(*body_velocity(x,y,yaw,yaw,budget))
            u,v,w=struct.unpack(">hhh",b[3:9])
            assert w==0 and abs(u)+abs(v)<=budget*1000
            assert tuple(round(z*1000) for z in out)==(c*u+s*v,s*u-c*v)


def test_projection_and_limits():
    x=torch.tensor([[.4,.4],[.5,.2],[-.65,0],[0,-.15],[.2,-.1],[.6,-.6],
                    [float("nan"),.2],[.1,float("inf")]])
    out,bad=translated(x,.30,True)
    assert bad.tolist()==[False]*5+[True]*3
    np.testing.assert_allclose(out, [[.149,.149],[.298,0],[-.298,0],[0,-.15],[.199,-.099],
                                     [0,0],[0,0],[0,0]],atol=1e-6)
    for bad_limit in (float("nan"),.002,.651):
        with pytest.raises(ValueError):
            translated(x,bad_limit)


def test_mode_lifetime_and_side(monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp,"to_torch",lambda x:x)
    class Fake:
        dev="cpu"
        n=2
        _controls=19
        cmd=torch.tensor([[.5,.2,.5,.2],[float("nan"),0.,.6,.6]])
        health=torch.zeros(2,dtype=torch.int32)
        def step(self):
            self._controls+=1
    a=Fake()
    before=a.cmd.clone()
    with pytest.raises(ArithmeticError):
        with apply_motion(a,[[2,0],[1,1]],.30):
            a.step()
            np.testing.assert_allclose(a.cmd[0],[.298,0,.5,.2],atol=1e-6)
            assert torch.equal(a.cmd[1],torch.zeros(4)) and a.health.tolist()==[0,2]
            a.cmd.copy_(before)
            a.step()
            np.testing.assert_allclose(a.cmd[0],[.213,.085,.5,.2],atol=1e-6)
            raise ArithmeticError
    assert "step" not in vars(a)


def test_scoring():
    good=(True,1,False,True)
    bad=(False,-1,True,True)
    assert combine(bad,good)==good
    assert not combine(bad,(True,-1,False,True))[0]
    assert combine(good,(True,-1,True,True))==(True,1,True,True)
    data={(d,0,"ppo",s):{a:good for a in ARMS} for d in ("fixed","noise") for s in (0,1)}
    data["fixed",0,"ppo",0]["project"]=bad
    stats=report(data,1)
    assert stats["paired"]==3 and stats["totals"]["project"]["wins"]==2
    assert stats["serial_vs_legacy"]["ci97_5_pp"]==[0.,0.]


def test_archived_trials_and_reset_gold():
    root=Path(__file__).resolve().parents[1]/"results"/"mini_motion"
    summary=summarize(root)
    assert summary==json.loads((root/"score.json").read_text(encoding="utf8"))
    assert summary["match"]["paired"]==383
    assert all(summary[key]["mismatch"]==0 for key in ("regular","gold","match"))
    replay=stages(root)
    for key,group in replay.items():
        recorded=summary["match"]["totals"] if key=="all" else summary["match"]["groups"][key]
        for arm,outcome in group["by_regular"].items():
            for value in ("wins","draws"):
                assert outcome["match_by_gold"][arm][value]==recorded[arm][value]
    assert replay["all"]["by_regular"]["serial"]["match_by_gold"]["project"]["wins"]==233
    assert replay["raid"]["by_regular"]["serial"]["ties"]==59
