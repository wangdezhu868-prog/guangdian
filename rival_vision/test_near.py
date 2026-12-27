from types import SimpleNamespace
import numpy as np
import pytest
from .near import NearStack
from .near_eval import example,SIZE,POSE
from .glyph import GlyphBatch
from concurrent.futures import ThreadPoolExecutor

class Chess:
    def detect(self,im,cal,pose):
        return dict(frame="field",units="mm",pieces=[],visible_polygon_mm=[cal.to_field(p,pose).tolist() for p in cal.target_polygon])

class Rival:
    threshold=.45
    def detect(self,im,key,t):
        assert key!="near"
        return []


def example_stack():
    return NearStack({k:example(k) for k in ("near","front")},detector=Rival(),chess=Chess())

@pytest.mark.parametrize("skew,include",[(0.,True),(-.008,True),(-.035,True),(.008,False),(-.036,False)])
def test_gold_uses_primary_exposure(skew,include):
    stack=example_stack()
    frames={"front":(1.,None),"near":(1.+skew,None)}
    b=stack.infer_golden(frames,lambda t:POSE)
    assert ("near" in b[3])==include
    assert b[1]["time_s"]==1.
    if include:assert b[3]["near"]==1.+skew
    assert stack.infer_golden({"near":(1.,None)},lambda t:POSE) is None
    assert stack.infer_golden(frames,lambda t:None if t==1. else POSE) is None
    with pytest.raises(ValueError):stack.infer_golden({"near":(float("nan"),None)},lambda t:POSE)
    if skew>0:
        regular=stack.infer(frames,lambda t:POSE)
        assert regular[1]["time_s"]==1.+skew
        with ThreadPoolExecutor(max_workers=2) as p:
            assert stack.infer(frames,lambda t:POSE,pool=p)==regular

def test_refuse_unmapped_and_wrong_plane():
    near=example("near")
    with pytest.raises(ValueError):NearStack({"near":near})
    with pytest.raises(ValueError):NearStack({"near":dict(near,plane_z_mm=0.),"front":example("front")},detector=Rival(),chess=Chess())
    with pytest.raises(ValueError):NearStack({"front":example("front")},piece_views=("front",))

def test_classifier_preserves_xy_and_validity():
    batch=GlyphBatch.__new__(GlyphBatch)
    batch.threshold=.8
    im=np.zeros((SIZE[1],SIZE[0],3),np.uint8)
    cal=example_stack().maps["near"]
    p=dict(team="red",kind="rook",value=5,x=1200.,y=1050.,image_xy=[330.,175.],id=1,detector_score=.8,team_confidence=.8)
    packet=dict(pieces=[p])
    for cls,kind in ((7,"rook"),(0,"king")):
        y=np.zeros((1,14))
        y[0,cls]=30.
        batch.net=SimpleNamespace(run=lambda names,args:[y])
        result=batch.refine(im,cal,packet)["pieces"][0]
        assert result["kind"]==kind and (result["x"],result["y"])==(p["x"],p["y"])
    assert batch.refine(im,cal,dict(pieces=[p]*33))["glyph_abstention"]=="too_many_centers"
    assert batch.refine(im,cal,dict(pieces=[]))["pieces"]==[]
    assert packet["pieces"][0]["kind"]=="rook"
