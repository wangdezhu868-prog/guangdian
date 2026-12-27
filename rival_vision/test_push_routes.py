import json
import numpy as np
from . import push_routes as r


def test_xy_only_identical_scores_and_capacity():
    slots = np.array([[500,900,0,5,.4,.14,0,5,0],[550,900,0,5,.2,.6,1,4,0],
                      [530,800,0,5,.1,.13,0,5,0],[500,900,1,3,.2,.9,0,0,3]],np.float32)
    hits = [dict(x=x,y=y,team="red",kind="rook") for x,y in [(544,900),(530,800)]]
    old = slots.copy()
    revised,n = r.correct(slots,hits)
    assert n==1 and revised[1,0]==544
    old[1,0]=544
    assert np.array_equal(old,revised) and slots[1,0]==550
    assert r.correct(slots,[dict(h,kind="unknown") for h in hits])[1]==0


def test_exact_recorded_routes_and_memory_intervention():
    data = r.report()
    assert data == json.loads((r.pc.ROOT/"routes.json").read_bytes())
    assert data["sent_frames"] == 0 and data["all"]["frames"] == 221
    assert data["all"]["held_route"] == 33 and not data["all"]["held_actual_avoid"]
    assert not data["all"]["held_detour_diff"] and not data["all"]["held_xy_changes_blitz"]
    assert data["check"]["frames"] == 46 and data["check"]["old_hits"] == 242
    assert data["check"]["adjusted_hits"] == 334
    assert not data["all"]["appeared"] and not data["all"]["vanished"]
