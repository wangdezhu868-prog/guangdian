from types import SimpleNamespace
import pytest
import numpy as np
from strategy_v2.mind_camera import combine,MultiBelief


def cam(x,team="red",kind="pawn",x0=0):
    p=dict(x=x,y=240,team=team,kind=kind,value=1,confidence=.92)
    poly=[[x0,0],[x0+500,0],[x0+500,500],[x0,500]]
    return dict(units="mm",frame="field",pieces=[p],visible_polygon_mm=poly)


def test_cross_view_dedup_disagreement_and_gap():
    view=combine({"front":(.30,cam(230)),"right":(.32,cam(235,"white","rook")),
                  "back":(.35,cam(1420,x0=1200))})
    assert "front" not in view["views"] and len(view["pieces"])==2
    conflict=combine({"front":(.31,cam(230)),"right":(.32,cam(235,"white","rook"))})
    assert len(conflict["pieces"])==1
    assert conflict["pieces"][0]["team"]=="unknown" and conflict["pieces"][0]["value"] is None
    b=MultiBelief(0)
    b.regions=view["visible_regions_mm"]
    b.tracks[:3,0]=[240,825,1400]
    b.tracks[:3,1]=240
    b.tracks[:3,4]=1.
    b.tracks[:3,5]=.95
    b.update(np.array([400,820,-1,-1,0,0,0],np.float32),[],True)
    assert b.misses[:3].tolist()==[1,0,1]


def test_reject_uncalibrated_or_stale_input():
    with pytest.raises(ValueError):
        combine({"bad":(0.,dict(frame="robot",units="mm",pieces=[]))})
    with pytest.raises(ValueError):
        combine({"bad":(float("nan"),cam(300))})
    a=cam(300)
    a["pieces"].append(dict(a["pieces"][0],x=367))
    b=combine({"left":(0.,a),"front":(.01,cam(301))})
    assert len(b["pieces"])==2 and len(b["pieces"][0]["views"])==2
