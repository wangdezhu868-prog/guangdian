"""Read-only checks for the sensitivity report on the two original fork archives."""
import csv
import json

import numpy as np
import pytest

from strategy_v2 import mini_influence as m


def test_direction_is_conditioned_on_both_pairs_changing():
    x=np.zeros((4,4,2),int)
    x[0,:3,0]=1
    x[1,1,1]=-1
    x[2,0]=[1,-1]
    s=m.influence(x,[4,8,12,16])
    assert s["per_board"]=={"3":1,"-1":1,"0":2} and s["cancelling"]==1
    assert (s["positive"],s["negative"],s["net"])==(1,1,2)
    assert s["leave_one_out_net"]==[-1,3] and s["example_removals"]==[4]
    assert s["different_opponents_same_side"]["same"]==3
    assert s["different_opponents_same_side"]["opposite"]==0
    assert s["opposite_sides_same_opponent"]["opposite"]==1
    assert s["side"]["red"]["net"]==4 and s["side"]["white"]["net"]==-2
    for k in ("same","opposite"):
        assert m.influence(-x,[4,8,12,16])["different_opponents_same_side"][k]==s["different_opponents_same_side"][k]
    assert m.influence(-x,[4,8,12,16])["example_removals"]==[4]
    assert m.influence(x*0,[4,8,12,16])["min_removals_to_erase_sign"]==0
    with pytest.raises(ValueError):
        m.influence(x*2,[4,8,12,16])


def test_clocks_cannot_turn_new_seeds_into_a_replay():
    def group(base):
        return [dict(domain=d,index=i,beat=beat,mcu=mcu,seed=base+100*k+i,
                     dr=0,offsets=[base],cost=[base]) for k,d in enumerate(m.DOMAINS)
                for i in range(60) for beat,mcu in [m.f.g.phase(m.f.g.SEEDS[d]+i)]]
    a,b=group(0),group(300)
    z=m.match_clocks(a,b)
    assert z["pairs"]==120 and z["same_offset_vectors"]==z["same_cost_vectors"]==0
    with pytest.raises(ValueError,match="shared"):
        m.match_clocks(a,a)
    b[-1]["mcu"]+=1
    with pytest.raises(ValueError,match="phase"):
        m.match_clocks(a,b)


def test_archives_by_board_and_side():
    original=m.f.SEEDS.copy()
    out,rows=m.audit()
    assert m.f.SEEDS==original
    root=m.f.ROOT/"results"
    assert out==json.loads((root/"mini_influence.json").read_text("utf8"))
    with (root/"mini_influence.csv").open(encoding="utf8",newline="") as stream:
        assert list(csv.DictReader(stream))==[{k:str(v) for k,v in row.items()} for row in rows]
    assert len({r["seed"] for r in rows})==len(rows)==240
    for i,k in enumerate(("discovery","replication")):
        current=[r for r in rows if r["study"]==k]
        study=out["studies"][k]
        for arm,expect in dict(empty=(2,2),now=(-10,22),occupied=(-17,25),glide=(-20,26)).items():
            s=study["arms"][arm]
            assert s["net"]==expect[i]==sum(b[arm] for b in current)
            assert s["net"]==sum(v["net"] for v in s["strata"].values())
            assert s["net"]==sum(v["net"] for v in s["side"].values())
            assert s["net"]==sum(v["net"] for v in s["role"].values())
            for b in current:
                assert b[arm]==sum(v for field,v in b.items() if field.startswith(arm+"_"))
            assert sum(s["per_board"].values())==120
            assert s["different_opponents_same_side"]["pairs"]==1440
            assert s["opposite_sides_same_opponent"]["pairs"]==480
            parts=out["shift"][arm]["phase_comparisons"]
            assert sum(p["pairs"] for p in parts.values())==120
            assert sum(p[("old","new")[i]] for p in parts.values())==expect[i]
            if arm in ("occupied","glide"):
                assert s["net"]==sum(v[arm]["net"] for v in study["overlap"].values())
