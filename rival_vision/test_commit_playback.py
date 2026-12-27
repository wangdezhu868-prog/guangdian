"""No GPU or devices. The final test separately exercises the real CPU ONNX pipeline."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import commit_playback as p

ARCHIVE = Path(__file__).resolve().parent/"results"/"consumption"


def step(gate, call, *, forward=True, proposal=10, native=False, feasible=True, skill=0,
         phase=0, push=3, birth=.15, deadline=8., now=.75, x=1500., fix=None):
    before = dict(skill=skill, phase=phase, push_phase=push, meta=[birth, deadline],
                  stall=[.15, 1500., 1000.])
    return gate.step(call, forward, proposal, native, feasible, before, [x, 1000.], now, fix)


def test_real_forward_streak_and_push_protection():
    gate = p.Gate("twice")
    first = step(gate, 0)
    reuse = step(gate, 1, forward=False, feasible=False)
    second = step(gate, 2)
    assert first["count"] == reuse["count"] == 1
    assert not first["forced"] and not reuse["forced"] and second["forced"]
    active = step(gate, 3, forward=False, skill=10, birth=.75)
    assert active["count"] == 0 and not active["forced"]
    assert not step(gate, 4, skill=10, birth=.75)["denied"]
    assert not step(gate, 0, phase=2)["forced"]
    pushing = step(gate, 1, phase=3)
    assert pushing["count"] == 2 and pushing["pushing"] and not pushing["forced"]
    # The sentinel push_phase=5 is explicitly excluded from the kernel's push guard.
    step(gate, 0, phase=4, push=5)
    assert step(gate, 1, phase=5, push=5)["forced"]


@pytest.mark.parametrize("change", [
    dict(native=True), dict(proposal=9), dict(feasible=False), dict(skill=10),
    dict(skill=-1), dict(phase=6), dict(deadline=.75), dict(now=1.501, x=1534.9)])
def test_intervening_ineligible_forward_clears_history(change):
    gate = p.Gate("twice")
    assert step(gate, 0)["count"] == 1
    lost = step(gate, 1, **change)
    assert lost["count"] == 0 and not lost["forced"]
    assert not step(gate, 2)["forced"]


def test_identity_deadline_recovery_and_strict_stall_distance():
    gate = p.Gate("twice")
    assert step(gate, 0)["count"] == 1
    assert step(gate, 1, skill=1)["count"] == 1
    assert step(gate, 2, skill=1, birth=.45)["count"] == 1
    assert step(gate, 0, skill=1, birth=.45)["count"] == 1
    assert step(gate, 1, forward=False, skill=1, birth=.45, deadline=.75)["count"] == 0
    assert step(gate, 2, now=1.501, x=1535.)["alive"]
    with pytest.raises(ValueError):
        step(gate, 4)
    with pytest.raises(ValueError):
        step(gate, 0, forward=False, native=True)


def test_two_fixes_require_new_measurements_on_both_forwards():
    gate = p.Gate("two_fixes")
    step(gate, 0, now=.45, fix=350_000_000)
    step(gate, 1, forward=False, now=.6, fix=500_000_000)
    missing = step(gate, 2, now=.75)
    assert missing["eligible"] and not missing["forced"]
    assert not step(gate, 3, now=1.05, fix=950_000_000)["forced"]
    assert not step(gate, 4, now=1.15, fix=950_000_000)["forced"]
    assert step(gate, 5, now=1.25, fix=1_200_000_000)["forced"]
    step(gate, 0, now=.45)
    step(gate, 1, forward=False, now=.6, fix=500_000_000)
    assert not step(gate, 2, now=.75, fix=650_000_000)["forced"]
    assert step(gate, 3, now=1.05, fix=950_000_000)["forced"]


@pytest.mark.parametrize("fail", [False, True])
def test_scoped_hook_observes_calls_not_tick_parity_and_restores(fail):
    skills = p.PushSkillLibraryCPU(0)
    skills.exec_skill, skills.exec_phase, skills.exec_pphase = 0, 0, 3
    skills.exec_meta[1] = 10.
    skills.best_aff[10, 0] = 1.
    select = lambda obs, mask:(10, False)
    head = SimpleNamespace(step=select)
    bot = SimpleNamespace(onnx_single=head, action_filter=None, skills=skills, tick_count=0,
                          new_cam=False, opp_model=SimpleNamespace(fresh=None))
    car = np.asarray([1500.,1000.,-1.,-1.,0.,0.,0.])
    def call(i, forward):
        bot.tick_count = i
        decision = head.step(None,None) if forward else (10, False)
        return bot.action_filter(car, None, None, None, .15*(i+1), *decision)
    try:
        with p.install(bot, "twice") as events:
            assert call(0, True) == (10, False)
            assert call(1, True) == (10, True)
            assert call(0, True) == (10, False)
            assert call(1, False) == (10, False)
            assert [e["count"] for e in events] == [1, 2, 1, 1]
            if fail:
                raise RuntimeError("abort")
    except RuntimeError as error:
        assert fail and str(error) == "abort"
    assert bot.action_filter is None and bot.onnx_single.step is select
    with p.install(bot, "push") as events:
        assert events is None and bot.action_filter is None and head.step is select
    bot.action_filter = object()
    with pytest.raises(ValueError):
        with p.install(bot, "twice"):
            pytest.fail("must not replace another intervention")


def verify(result):
    assert result["sent_frames"] == 0 and result["source"] == "synthetic"
    for name in p.ARMS[1:]:
        trial = result["calls"][name]
        forced = [c for c in trial if c["forced"]]
        assert all(c["forward"] and c["committed"] and not c["native"] and not c["pushing"]
                   and c["prior_skill"] == 0 and c["active_skill"] == 10 for c in forced)
        if name == "two_fixes":
            assert all(c["two_fixes"] and c["visual_evidence"] == "confirmed" for c in forced)
        diff = result["comparison"][name]
        assert diff["forced_s"] == ([.75, 2.25] if result["team"] == "white" else [])
        base = result["calls"]["push"]
        for key in ("active_skill", "request_m_s", "preview_frame_hex"):
            times = [a["now_s"] for a,b in zip(base, trial, strict=True) if a[key] != b[key]]
            assert diff["changed_at_s"][key] == times
            assert diff["changed_calls"][key] == len(times)


@pytest.mark.parametrize("team", ["white", "red"])
def test_archived_arms_sha_recompute_and_pairing(team):
    raw = (ARCHIVE/f"twice_{team}.json").read_bytes()
    saved = json.loads((ARCHIVE/f"twice_{team}_audit.json").read_text(encoding="utf8"))
    assert sha256(raw).hexdigest() == saved.pop("input_sha256")
    data = json.loads(raw.decode("utf-8-sig"))
    result = p.audit(data)
    assert result == saved and result["team"] == team
    assert result["session_sha256"] == "3af6f2c1d047d399bcb9243aeb39b03490ebfcb569a61e3e846b8bfe8e09fee3"
    assert result["actor_sha256"] == "c07fb35777ed15c435d027f604c431baaef09ba3bef575c594038e71333dc95b"
    verify(result)
    for diff in result["comparison"].values():
        assert diff["changed_calls"] == dict(active_skill=8 if team == "white" else 0,
                                             request_m_s=0, preview_frame_hex=0)
    assert all(len(result["calls"][arm]) == 16 for arm in p.ARMS)
    control, trial = data["arms"]["push"], data["arms"]["twice"]
    trial["filter_events"][0]["forced"] = True
    with pytest.raises(ValueError, match="filter did not match"):
        p.inspect("twice", trial)
    trial["filter_events"][0]["forced"] = False
    trial["session_sha256"] = "other"
    with pytest.raises(ValueError, match="different playback"):
        p.compare(control, trial, result["calls"]["push"], result["calls"]["twice"])


def test_inference_three_policies_on_one_static_board():
    import cv2
    from . import closed_loop as loop
    cv2.setNumThreads(1)
    with loop.models() as root:
        data = p.demo(root, "white")
    result = p.audit(json.loads(json.dumps(data, allow_nan=False)))
    verify(result)
    # A route commit can point along the same axis at the same speed.
    for diff in result["comparison"].values():
        assert diff["changed_calls"]["active_skill"] > diff["changed_calls"]["request_m_s"]
    stock = json.loads((ARCHIVE/"commit_white_audit.json").read_text(encoding="utf8"))
    assert stock["session_sha256"] == result["session_sha256"]
    for old, cur in zip(stock["calls"], result["calls"]["push"], strict=True):
        assert all(old[k] == cur[k] for k in ("tick_ns", "active_skill", "proposal", "forward", "committed"))
