import json
import numpy as np
import pytest
from . import plate_choice as p, plate_lookup as lookup, plate_shuffle as sh, plate_transfer as tr


def test_transport_and_ticks():
    a=p.controls(-4)
    b=p.controls(4)
    assert a.shape==(1080,2)
    np.testing.assert_array_equal(a[:,0],b[:,0])
    np.testing.assert_array_equal(a[:,1],-b[:,1])
    assert not np.any(a[:32]) and not np.any(a[-60:])
    assert a[:,0].min()<-.29 and a[:,1].min()<-.29
    assert np.abs(a).sum(1).max()<=.30
    with pytest.raises(ValueError):
        p.controls(3)


def test_archive_replays_one_vision_choice_and_a_scored_motion():
    data=json.loads(p.OUT.read_bytes())
    assert len(data["cases"])==13 and data["sent_frames"]==0
    name,path=next(p.sources())
    original=json.loads(path.read_bytes())
    model=p.sim.field()
    actions={k:p.controls(k) for k in p.LANES}
    pred,c=p.predict(model,actions,original["packets"][0])
    assert c==data["cases"][name]["choice"] and pred==data["cases"][name]["estimated"]
    ref=original["reference"]
    k=c["known"]
    assert p.rollout(model,ref["initial_mm"],ref["labels"],actions[int(k)])==data["cases"][name]["scored"][k]


def test_bank_never_needs_reference_labels_and_reproduces_forecasts():
    full=json.loads(p.OUT.read_bytes())
    bank=lookup.library()
    for (name,path),(geometry,xy,masks) in zip(p.sources(),bank,strict=True):
        assert name==geometry and masks.shape==(9,len(xy))
        pieces=json.loads(path.read_bytes())["packets"][0]["pieces"]
        got=lookup.query([(geometry,xy,masks)],list(reversed(pieces)))
        assert got["matched"]==len(xy)
        assert got["values"]==[full["cases"][name]["estimated"][str(k)]["known"] for k in p.LANES]
    assert lookup.query(bank,[])["lane"]=="pass"
    assert lookup.query(bank,[dict(x=500.,y=150.,team="white",kind="king",view="rear")])["matched"]==0
    with pytest.raises(ValueError):
        lookup.query(bank,[dict(x=200.,y=300.,view="front")])


def test_replay_shuffled_geometry_with_and_without_same_template():
    scores=sh.report()
    assert len(scores["cases"])==52 and scores["sent_frames"]==0
    alt=tr.evaluate()
    assert alt==json.loads(tr.OUT.read_bytes())
    for name,xy in sh.layouts():
        d=json.loads((sh.ROOT/(name+".json")).read_bytes())
        assert len(d["trace"])==2 and all(a["elapsed_ns"]==50000000 for a in d["trace"])
        assert d["xy"]==xy
        assert alt["cases"][name]["template"]!=name.rsplit("_",1)[0]
        y=scores["cases"][name]["earned"]
        assert y["oracle"]>=max(y.values()) and y["oracle"]>=alt["cases"][name]["earned"]
    assert sum(q["earned"]["lookup"] for q in scores["cases"].values())==scores["totals"]["lookup"]["total"]


def test_shuffle_reconstructs_unseen_physics():
    name,xy=next(sh.layouts())
    d=json.loads((sh.ROOT/(name+".json")).read_bytes())
    actions={k:p.controls(k) for k in p.LANES}
    model=p.sim.field()
    assert p.predict(model,actions,d["packet"])==(d["estimated"],d["choice"])
    for k in (0,-4,6):
        assert p.rollout(model,xy,d["labels"],actions[k])==d["scored"][str(k)]
