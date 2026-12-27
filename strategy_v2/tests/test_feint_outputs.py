"""Regression tests for frozen PSRO deployment and physical replay encodings."""
import json
import pytest

from strategy_v2.feint_mixture import draw_profile
from strategy_v2.feint_view import build
from strategy_v2.feint_fork_report import summarize


def test_draw_is_seeded_and_support_checked():
    l={"arms":["bank","read","chase"],"solver":{"mixture":[.25,.75,0.]}}
    assert draw_profile(l,13)==draw_profile(l,13)
    assert {draw_profile(l,i) for i in range(100)}=={"bank","read"}
    for invalid in ([.5,.5,.1],[.5,.4,.1],[-1.,2.,0.],[.5,float("nan"),0.]):
        l["solver"]["mixture"]=invalid
        with pytest.raises(ValueError):
            draw_profile(l,1)


def test_view_accepts_raw_simulator_colors(tmp_path):
    src=tmp_path/"cases.json"
    f=dict(xy=[[100,500]]*34,score=[1,0],intent=-1,stage=0,hits=0)
    c=dict(title="safe</script>",rival="bank",colors=[1,2]*16,values=[5]*32,
           arms=[dict(frames=[f],name="bank",points=1.)],side=0,dt=.3,start=20.25)
    src.write_text(json.dumps({"cases":[c]}),encoding="utf8")
    out=build(src,tmp_path/"replay.html").read_text("utf8")
    assert '"colors":[0,1,0,1' in out
    assert "safe</script>" not in out
    assert json.loads(src.read_text())["cases"][0]["colors"]==[1,2]*16


def test_fork_common_support_and_restarts(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps(dict(layouts=2,pairs=[["read","bank"]])))
    arms={k:dict(points=[1.,0.,.5,1.],stage0=[1,1,3,3],score=[[1,2]]*4,
                 restart=[0,0,0,0],away=[1,0,0,0],returned=[0,0,1,1],own_delta=[0]*4,rival_delta=[0]*4)
          for k in ["bank","read","direct","repeat"]}
    arms["direct"]["restart"][1]=1
    arms["repeat"]["points"][3]=-1.
    (tmp_path/"fork.json").write_text(json.dumps(dict(arms=arms,initial=[[2600,0],[2250,0],[820,0],[780,0]])))
    r=summarize(tmp_path)
    assert r["clean"]==2 and r["common_valid"]==3
    assert r["groups"]["draw"]["sensitivity_including_restarts"]["n"]==2
    assert r["groups"]["recall"]["near_goal_only"]["n"]==1
    assert r["groups"]["draw"]["overall"]["read_vs_direct"]["movement_pp"]==0
