import json
import pytest
from strategy_v2 import mini_commit_motion as m


@pytest.mark.parametrize("budget",[.30,.65])
def test_quantized_request(budget):
    q=round(1000*(budget-.002))
    assert m.request((0,.65),budget)==[0,q]
    assert m.request((-.65,0),budget)==[-q,0]
    assert sum(map(abs,m.request((-.4,.4),budget)))<=q+1


def test_equal_prefix_and_real_commands():
    data=m.study()
    assert data==json.loads((m.SOURCE.parents[3]/"strategy_v2/results/mini_commit_motion.json").read_text(encoding="utf8"))
    assert len(data["trials"])==12
    for t in data["trials"]:
        times=[]
        for a,b in zip(t["push"]["trace"],t["twice"]["trace"]):
            assert a["ms"]==b["ms"]
            if a["request"]!=b["request"]:
                times.append(a["ms"])
            elif not times:
                assert a["xy"]==b["xy"]
        assert t["first_ms"]==(times[0] if times else None)
        assert not times or times[0]>=150
        for name in ("push","twice"):
            r=t[name]
            assert (r["reason"]=="push_ready")==(r["trace"][-1]["phase"]>=3)
            for row in r["trace"]:
                assert sum(map(abs,row["request"]))<=round(t["limit"]*1000)
