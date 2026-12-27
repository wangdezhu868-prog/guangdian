"""Re-run the static choice evaluation and check that the front tap stays isolated."""
from hashlib import sha256
import json
import numpy as np
from .lane_eval import summarize,offers,score,ROOT,POSE,TAGS
from .two_views import TwoViewGlyph
from .near_eval import example

def test_lane_score():
    zero=offers([])
    assert zero.tolist()==[0,0,0]
    t=offers([dict(x=1200,y=POSE[1]-170,team="white",kind="king"),
              dict(x=1200,y=POSE[1]-100,team="red",kind="pawn"),
              dict(x=1200,y=POSE[1]+170,team="red",kind="cannon")])
    assert t.tolist()==[0,9,-3]
    assert score(t,zero)[:5]==[9,0,0,0,1]
    assert score(t,t)[:5]==[0,9,1,0,0]
    assert score(t,-t)[:5]==[12,-3,0,1,0]

def test_different_scenes():
    a=json.loads((ROOT/"lanes.json").read_text("utf8"))
    f=ROOT/"lane_rows.json"
    assert sha256(f.read_bytes()).hexdigest()==a["rows"]
    rows=json.loads(f.read_text("utf8"))
    assert len({r["seed"] for r in rows})==a["n"]
    b=summarize(rows)
    for k,v in b.items():assert a[k]==v
    assert all(r[k][0]==0 for r in rows for k in TAGS)

def test_two_glyph_camera_roles():
    class Glyph:
        def refine(self,im,cal,packet):
            seen.append(im)
            return packet
    class Opp:
        threshold=.5
        def detect(self,im,name,t):
            rivals.append((name,t))
            return []
    class Chess:
        def detect(self,im,cal,pose):return {"pieces":[]}
    seen,rivals=[],[]
    s=TwoViewGlyph({k:example(k) for k in ("near","front")},glyph=Glyph(),detector=Opp(),chess=Chess())
    for k in ("front","near"):s._view(k,1.,k,POSE)
    assert seen==["front","near"] and rivals==[("front",1.)]
