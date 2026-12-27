from copy import deepcopy

import numpy as np
import pytest
import torch

from strategy_v2 import mini_signal as sig
from strategy_v2 import mini_signal_score as recount


def test_channel_does_not_change_sensor_buffers_or_other_seat():
    n=2
    ids=torch.arange(8*n)
    seats=ids%2
    raw=torch.zeros(8*n,2,7)
    raw[:,:,:2]=torch.arange(8*n*4).view(8*n,2,2)
    raw[:,0,2:]=torch.tensor([20.,40.,-80.,500.,1.])
    raw[:,1,2:]=torch.tensor([84.,22.,100.,12.,1.])
    hidden=torch.tensor([-1.,-1.,0.,0.,0.])
    history=hidden.expand(8*n,5).clone()
    used=torch.empty_like(raw)
    for tick in range(4):
        if tick==1:
            raw[:,:,2:]=hidden
        if tick==2:
            raw[:,:,:]=500.
            raw[:,:,6]=1.
        prev=raw.clone()
        last=history.clone()
        sig.intervene(raw,used,history,ids,seats,n)
        assert torch.equal(prev,raw)
        assert torch.equal(used[ids,1-seats],raw[ids,1-seats])
        assert torch.equal(used[:,:,:2],raw[:,:,:2])
        assert torch.equal(history,raw[ids,seats,2:])
        for i in ids.tolist():
            expected=prev[i,i%2,2:].clone()
            if i//n%4==1:
                expected=hidden
            elif i//n%4==2:
                expected[2:4]=0
            elif i//n%4==3:
                expected=last[i]
            assert torch.equal(used[i,i%2,2:],expected)


def test_new_boards_matched_clocks():
    old={b for _,_,group in sig.g.batches() for b,_,_ in group}
    fresh=set()
    for domain,seed,group in sig.batches():
        a=sig.schedule(group).reshape(8,120,-1)
        assert np.array_equal(a[:4,:,0],np.ones((4,120)))
        assert np.array_equal(a[4:,:,0],np.full((4,120),2))
        assert (a[:,:,1:]==a[0:1,:,1:]).all()
        for i,(b,_,_) in enumerate(group):
            x=sig.g.SEEDS[domain]+b-sig.SEEDS[domain]
            phase,driver=sig.g.phase(x)
            expected=sig.g.timeline(sig.g.costs(b),phase,driver,True)
            assert (a[0,i,2:]==(expected+4999)//5000).all()
            fresh.add(b)
    assert len(fresh)==120 and fresh.isdisjoint(old)


ROOT=sig.ROOT/"results/mini_signal"


def test_signal_recount():
    results=recount.scores(ROOT)
    assert results==sig.read(ROOT/"score.json")
    assert (results["boards"],results["starts"],results["invalid"])==(120,960,0)
    for name in sig.ARMS:
        z=results["totals"][name]
        for key in ("wins","alerts","risk_games","press600","wire_delta_ge100"):
            for column in ("domain","role"):
                assert sum(part[name][key] for part in results[column].values())==z[key]
        assert z["outcome_flips"]<=z["first_differences"]["wire"]<=z["ever"]
    for a,b in sig.PAIRS:
        v=results["paired"][a+"_vs_"+b]
        assert v["added"]-v["lost"]==results["totals"][a]["wins"]-results["totals"][b]["wins"]


def test_signal_attribution_rejects_corruption():
    d,s,group=next(sig.batches())
    games=recount.load_batch(ROOT/f"{d}_{s}.csv",d,group,sig.ARMS)
    row=next(r for r in games if r["late"]["wire"]>=0)
    z,ref=row["late"],row["lag"]
    recount.check_arm(z,ref,1)
    for edit in ({"input":z["input"]-1},{"wire":-1},{"feed":z["first_fix"]},
                 {"choice":1},{"arm_x":z["ref_x"],"arm_y":z["ref_y"]},{"ref_y":999}):
        with pytest.raises(ValueError):
            recount.check_arm(dict(z,**edit),ref,1)
    bad=deepcopy(ref)
    bad["winner"]=3
    with pytest.raises(ValueError):
        recount.check_arm(bad,ref,0)
