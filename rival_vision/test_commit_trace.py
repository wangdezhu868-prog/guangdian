"""Pure diagnostic contracts, followed by one separately selectable CPU ONNX test."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import commit_trace as c

ARCHIVE = Path(__file__).resolve().parent/"results"/"consumption"


@pytest.mark.parametrize("team", ["white", "red"])
def test_archived_switch_sha_and_offline_audit(team):
    raw = (ARCHIVE/f"commit_{team}.json").read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    expected = json.loads((ARCHIVE/f"commit_{team}_audit.json").read_text(encoding="utf8"))
    assert expected.pop("input_sha256") == sha256(raw).hexdigest()
    out = c.audit(data)
    assert out["source"] == "synthetic" and out["library"] == "push" and out["team"] == team
    assert out["raw_head_recorded"] and out["sent_frames"] == 0
    # The raw float32 logits must match exactly. Allow last-bit differences of
    # exp() across platforms for the displayed sigmoid probability alone.
    for row in expected["calls"]:
        signal = row["switch_signal"]
        if signal is not None:
            signal["probability"] = pytest.approx(signal["probability"], rel=1.e-14, abs=1.e-16)
    assert out == expected
    assert out["counts"]["forwards"] == 9 and out["counts"]["calls"] == 16
    assert out["counts"]["commits"] == 2 and out["counts"]["blitz_commits"] == 0
    if team == "red":
        assert out["counts"]["blitz_proposals"] == 0
        return
    blitz = [r for r in out["calls"] if r["proposal"] == 10]
    assert len(blitz) == 12 and all(r["approaching_push"] and r["prior_skill"] == 0
        and r["proposed_feasible"] and r["triggers"] == [] for r in blitz)
    forwards = [r for r in blitz if r["forward"]]
    assert [r["switch_signal"]["logit"] for r in forwards] == [
        -2.7315750122070312, -2.423107385635376, -2.2974321842193604,
        -2.0779781341552734, -2.7584681510925293, -2.439535140991211, -2.2993223667144775]
    assert [r["now_s"] for r in forwards if r["first_pair_in_run"]] == [.75, 2.25]
    pairs = [r for r in forwards if r["blitz_pair"]]
    assert len(pairs) == 5 and sum(r["pair_distinct_exposures"] for r in pairs) == 4
    by_tick = {r["tick_ns"]:r for r in out["calls"]}
    assert [r["now_s"] for r in pairs if r["visual_evidence"] == "confirmed" and
            by_tick[r["previous_forward_ns"]]["visual_evidence"] == "confirmed"] == [.75, 2.25]
    repeated, = [r for r in pairs if not r["pair_distinct_exposures"]]
    before = by_tick[repeated["previous_forward_ns"]]
    assert before["latest_exposure_ns"] == repeated["latest_exposure_ns"] == dict(
        front=1_800_000_000, rear=1_800_000_000)
    assert (before["fix_age_ms"], repeated["fix_age_ms"]) == (250., 550.)
    assert not before["new_camera"] and not repeated["new_camera"]
    assert any(row["decision_ns"] == 2_500_000_000 and row["reason"] == "camera_timeout"
               and row["policy_execution"] is None for row in data["rows"])
    reset = by_tick[2_650_000_000]
    assert reset["epoch"] > repeated["epoch"] and reset["previous_forward_ns"] is None


@pytest.mark.parametrize("team", ["white", "red"])
def test_stock_archive_has_boolean_switch_but_no_reconstructed_logits(team):
    data = json.loads((ARCHIVE/f"plan_{team}.json").read_text(encoding="utf-8-sig"))
    result = c.audit(data)
    assert not result["raw_head_recorded"]
    assert all(x["switch_signal"] is None for x in result["calls"])
    assert result["counts"]["calls"] == 16 and result["counts"]["forwards"] == 9
    assert result["counts"]["commits"] == 2 and result["counts"]["blitz_proposals"] == 0
    assert sum(x["proposal"] == 9 for x in result["calls"]) == (12 if team == "white" else 0)
    assert result["counts"]["outcomes"] == {"started":2, "kept_running_route":14}
    assert result["sent_frames"] == 0
    with pytest.raises(ValueError):
        c.audit(dict(data, commit_trace_version=1, commit_library="stock", commit_heads=[]))


def test_forward_pairs_skip_reuses_but_not_another_selection_or_reset():
    seq = c.Sequence()
    def call(tick, *, fw=True, camera=True, proposal=10, epoch=1):
        signal = dict(skill=proposal, switch=False) if fw else None
        ex = dict(epoch=epoch, forward=signal, selected_skill=proposal, reused_selection=not fw,
                  execute=dict(proposed_skill=proposal, switch=False))
        cam = dict(exposure_ns=dict(front=tick-1, rear=tick-1)) if camera else None
        return seq.step(ex, tick, {"camera":cam})
    first = call(10)
    repeat = call(20, fw=False, camera=False)
    assert not first["blitz_pair"] and not repeat["blitz_pair"]
    assert repeat["forward_origin_ns"] == 10 and repeat["head_switch"] is None
    second = call(30, camera=False)
    assert second["blitz_pair"] and second["first_pair_in_run"]
    assert not second["pair_distinct_exposures"]
    assert not call(40, fw=False)["blitz_pair"]
    third = call(50, camera=False)
    assert third["blitz_pair"] and third["pair_distinct_exposures"]
    assert third["previous_forward_ns"] == 30 and third["consecutive_blitz_forwards"] == 3
    assert not third["first_pair_in_run"]
    assert call(60, proposal=0)["consecutive_blitz_forwards"] == 0
    assert not call(70)["blitz_pair"]
    reset = call(80, epoch=2)
    assert not reset["blitz_pair"] and reset["previous_forward_ns"] is None
    with pytest.raises(ValueError):
        call(90, epoch=3, fw=False)


@pytest.mark.parametrize("logit", [-1000., -.125, 0., .125, 1000.])
def test_strict_threshold_probability_and_mask(logit):
    logits = [0.]*12
    logits[8], logits[10] = 100., 5.
    mask = [1.]*12
    mask[8] = 0.
    raw = dict(skill_logits=logits, switch_logit=logit, mask=mask)
    action = dict(skill=10, switch=logit > 0.)
    signal = c.switch_signal(raw, action)
    assert 0. <= signal["probability"] <= 1. and signal["logit"] == logit
    if logit == 0:
        assert signal["probability"] == .5 and not action["switch"]
    for altered in [dict(action, skill=8), dict(action, switch=not action["switch"])]:
        with pytest.raises(ValueError):
            c.switch_signal(raw, altered)
    with pytest.raises(ValueError):
        c.switch_signal(dict(raw, switch_logit=float("nan")), action)


@pytest.mark.parametrize("now,phase,switch,viable,reason,outcome", [
    (1.35, 1, False, True, [], "kept_running_route"),
    (1.351, 1, False, True, ["stalled"], "changed_skill"),
    (1., 6, False, True, ["completed"], "changed_skill"),
    (1., 1, True, True, ["switch"], "changed_skill"),
    (1., 1, True, False, ["switch"], "candidate_unavailable"),
    (3., 1, True, True, ["expired", "stalled", "switch"], "changed_skill")])
def test_commit_predicates_and_stall_boundary(now, phase, switch, viable, reason, outcome):
    before = dict(skill=0, phase=phase, push_phase=3, meta=[0., 3.], stall=[0., 450., 1000.])
    ex = dict(plan=dict(before=before, now_s=now, car_v2=[450., 1000.], chosen={} if viable else None),
              execute=dict(switch=switch, active_skill=10 if outcome == "changed_skill" else 0,
                           route="committed" if outcome == "changed_skill" else "continued"))
    event = c.explain(ex)
    assert event["triggers"] == reason and event["outcome"] == outcome
    assert event["approaching_push"] is (phase < 3)
    ex["execute"]["route"] = "continued" if event["committed"] else "committed"
    with pytest.raises(ValueError):
        c.explain(ex)


class FakeSession:
    def __init__(self):
        self.n = 0

    def run(self, *args):
        self.n += 1
        return np.arange(12).reshape(1, 12), np.asarray([[-1.25]]), None, None


class FakeHead:
    def __init__(self):
        self.sess = FakeSession()

    def step(self, obs, mask):
        outputs = self.sess.run(None, {"obs":obs})
        return int(outputs[0].argmax()), bool(outputs[1][0,0] > 0)


class Bot:
    def __init__(self):
        self.onnx_single = FakeHead()
        self.skills = c.SkillLibraryCPU(0)
        self.tick_count = 0

    def command(self, *, elapsed_s):
        if self.tick_count == 0:
            assert self.onnx_single.step(None, np.ones(12)) == (11, False)
        self.tick_count += 1
        return elapsed_s


@pytest.mark.parametrize("fail", [False, True])
def test_instance_restored_and_no_forward_added(fail):
    bot = Bot()
    car = SimpleNamespace(sprint=bot, setting="observe", released=False)
    session = bot.onnx_single.sess
    def invoke():
        assert bot.command(elapsed_s=.1) == .1
        assert bot.command(elapsed_s=.2) == .2
        if fail:
            raise RuntimeError("after decision")
        return dict(sent_frames=0, golden=True, plan_trace_version=1)
    if fail:
        with pytest.raises(RuntimeError):
            c.record(car, invoke)
    else:
        report = c.record(car, invoke)
        first, reuse = report["commit_heads"]
        assert first["head"]["switch_logit"] == -1.25 and reuse["head"] is None
    assert session.n == 1 and bot.onnx_single.sess is session
    assert "command" not in vars(bot) and "step" not in vars(bot.onnx_single)


def test_inference_white_push_unchanged_action_and_distinct_forwards():
    import cv2
    from . import closed_loop
    cv2.setNumThreads(1)
    with closed_loop.models() as root:
        record = c.demo(root, "white", True)
    out = c.audit(json.loads(json.dumps(record, allow_nan=False)))
    expected = next(x for x in json.loads((ARCHIVE/"push.json").read_text(encoding="utf8"))
                    if x["team"] == "white")
    assert out["session_sha256"] == expected["session_sha256"] and out["raw_head_recorded"]
    decisions = [r for r in record["rows"] if r["policy_use"] is not None]
    for row, call, old in zip(decisions, out["calls"], expected["rows"], strict=True):
        baseline = old["push"]
        assert row["request_m_s"] == baseline["request"]
        assert call["tick_ns"] == old["tick_ns"] and call["active_skill"] == baseline["active"]
        assert call["proposal"] == baseline["proposal"] and call["forward"] == (baseline["forward"] is not None)
        if call["forward"]:
            assert call["switch_signal"]["logit"] <= 0. and call["head_switch"] is False
        else:
            assert call["switch_signal"] is call["head_switch"] is None
    counts = out["counts"]
    assert counts["blitz_proposals"] == 12 and counts["blitz_forwards"] == 7
    assert counts["blitz_reuses"] == 5 and counts["blitz_pairs"] == 5 and counts["blitz_pair_runs"] == 2
    assert 0 < counts["blitz_pairs_distinct_exposures"] < 5
    assert counts["blitz_outcomes"] == dict(kept_running_route=12) and counts["blitz_commits"] == 0
    assert out["sent_frames"] == 0
    record["commit_heads"][0]["head"]["switch_logit"] = 1.
    with pytest.raises(ValueError):
        c.audit(record)
