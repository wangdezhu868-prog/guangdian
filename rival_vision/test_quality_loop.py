"""Counterfactual timing, data partition and deliberate corruption checks."""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from . import quality_data as data, quality_loop as loop, quality_score as score, quality_speed as speed


def fix(ms, velocity=650.):
    return SimpleNamespace(time_s=ms/1000,xy=(925.,1090.),velocity=(0.,velocity))


def test_partitions_and_paired_exposures():
    keys = list(loop.cases())
    assert len(keys)==len(set(k for _,k in keys))==50
    assert Counter(g for g,_ in keys)==dict(prior=14,reference=2,empty=2,weak=4,held=24,empty_new=4)
    parts = [set(range(a,a+b)) for a,b in (data.TRAIN,data.VAL,data.HOLD)]
    parts += [{k[0] for _,k in keys},set(speed.SEEDS)]
    assert len(set.union(*parts))==sum(map(len,parts))
    for seed,dx in loop.HELD:
        assert {k[2] for _,k in keys if k[:2]==(seed,dx)}=={"continue","return"}


def test_extra_is_never_a_first_fix_and_respects_exposure_and_delivery():
    seen = score.Evidence()
    seen.observe(150,175,fix(150),2,False)
    assert seen.recent(300) is None
    seen.observe(200,285,fix(200),3,True)
    seen.observe(250,305,fix(250),4,False)
    assert seen.recent(300) is None
    seen.observe(300,325,fix(300),5,False)
    seen.observe(350,435,None,5,True)
    assert seen.recent(450)["time_s"]==.3
    assert seen.recent(599) and seen.recent(600) is None
    seen.observe(500,585,fix(500),6,True)
    assert seen.recent(600) is None
    with pytest.raises(ValueError):
        seen.observe(550,605,fix(600),7,False)


@pytest.mark.parametrize("hits",[0,1])
def test_timeout_does_not_restore_old_identity(hits):
    seen = score.Evidence()
    seen.observe(200,285,fix(200),2,True)
    seen.observe(250,305,fix(250),3,False)
    seen.observe(300,325,None,hits,False)
    assert seen.recent(450) is None
    seen.observe(400,455,fix(400),2,False)
    assert seen.recent(600) is None


def test_timing_errors_use_exposure_pose_and_clip_only_actor_input():
    f = fix(200)
    assert score.errors(vars(f),"continue",475,300)==[0.,0.,65.,0.]
    assert speed.errors(f,(925.,1090.),650)["forecast"]==0
    assert speed.errors(fix(200,1500.),(925.,1090.),0)==dict(velocity=1500.,position=0.,hold=0.,forecast=90.)


def test_scope_cannot_switch_live_constructor_permanently():
    previous = (loop.pipeline.RivalTracker,loop.p.c.closed_loop.GroundDetector,loop.paired_fix.RIVAL_MODEL)
    with pytest.raises(RuntimeError):
        with loop.experiment(loop.ROOT,"two"):
            assert loop.paired_fix.RIVAL_MODEL==loop.ROOT/"model"
            assert loop.score.RivalTracker is loop.pipeline.RivalTracker
            raise RuntimeError("broken run")
    assert previous==(loop.pipeline.RivalTracker,loop.p.c.closed_loop.GroundDetector,loop.paired_fix.RIVAL_MODEL)


def archive(arm="base",direction="continue"):
    key = (726161,475,direction,"watch","fixed")
    return loop.runs.unpack(loop.filename(loop.ROOT/"matches",arm,key)),key


def test_prefix_compares_intermediate_tracker_and_rejects_late_edit():
    a,_ = archive()
    b,_ = archive(direction="return")
    score.prefix(a,b)
    b["extra"][0]["internal_fix"] = not b["extra"][0]["internal_fix"]
    with pytest.raises(ValueError,match="intermediate"):
        score.prefix(a,b)


def test_claimed_model_and_velocity_are_checked_independently():
    meta = loop.protocol(loop.ROOT)
    z,k = archive("two")
    bad = deepcopy(z)
    bad["weights"]["rival"] = meta["configs"]["base"][0]["rival"]
    with loop.experiment(loop.ROOT,"two"):
        with pytest.raises(ValueError,match="identity"):
            loop.verify(bad,k,"two",meta)
        actual = score.audit(z,k,"two",meta)
        assert actual["end_ms"]>0
    with pytest.raises(ValueError,match="treatment"):
        loop.verify(z,k,"near",meta)
