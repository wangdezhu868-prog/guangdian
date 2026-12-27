"""Default contract tests use NumPy only. Run the inference tests in an isolated process."""
from copy import deepcopy
import gc
import json
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from . import route_evidence as a
from .policy_trace import PolicyTrace
from .policy_use import receipt
from .shadow_eval import HEADER


def live_record():
    """First hit, cached seen, new pair without a fix, pose loss and recovery."""
    rows = []
    for ms in (150, 300, 450, 600, 750, 900):
        t = ms*a.MS
        if ms in (600, 900):
            rows.append(dict(tick_ns=t, done_ns=t, observation=None, ages_s=None,
                reason="end" if ms == 900 else "pose_timeout", action="stop",
                policy_use=None, policy_execution=None))
            continue
        obs = cam = hit = None
        if ms != 300:
            pair = dict(front=t-100*a.MS, rear=t-100*a.MS)
            fix = (dict(cameras=["front"], time_s=.05, xy=[1200, 1000], velocity=[0., 0.])
                   if ms == 150 else None)
            obs = dict(exposure_ns=pair, ready_ns=t-10*a.MS, fix=fix)
            cam, hit = receipt(pair, obs["ready_ns"], t, fix)
        new = ms in (150, 750)
        kin = [1200, 1000, 0., 0., .15 if ms == 450 else 0.] if ms != 750 else [-1, -1, 0, 0, 99.]
        car = [800., 1000.] + ([1200, 1000, 0, 0, 1] if ms <= 300 else [-1, -1, 0, 0, 0])
        actor = [1., float(np.float32(400/3000)), 0., 0., 0.] if ms != 750 else [0.]*5
        fw = dict(start_ns=t, done_ns=t, opponent_memory_valid=ms != 750, opponent_obs=actor,
                  skill=10, switch=True) if new else None
        ex = dict(epoch=2 if ms == 750 else 1, call=0 if new else ms//150-1,
                  clock="observer_ns", enter_ns=t, exit_ns=t, model="fixture",
                  selected_skill=10, reused_selection=not new, request_changed=None if new else False,
                  forward=fw, execute=dict(proposed_skill=10, active_skill=10, switch=new,
                  prior_skill=-1 if new else 10, route="committed" if new else "continued",
                  gold_blitz_feasible=True),
                  route_input=dict(car_v2=car, kin_xyva=kin, phase=2, push_phase=3,
                                   remaining_mm=[[1600., 1000.] for _ in range(4)]))
        rows.append(dict(tick_ns=t, done_ns=t, observation=obs, policy_execution=ex,
                         action="gold_blitz", reason=None, ages_s=dict(camera=.25 if ms == 300 else .1),
                         policy_use=dict(camera=cam, fix=hit)))
    return dict(rows=rows, start_ns=0, deadline_ns=60*a.NS, source="synthetic", team="red",
                golden=True, timed_gold=False, clock="synthetic_ns", shadow_only=True,
                sent_frames=0, fresh=3, fixes=1, policy_trace_version=1, policy_execution_version=1,
                route_trace_version=1)


def test_actual_hit_cached_hit_unconfirmed_pair_and_reset():
    record = live_record()
    before = deepcopy(record)
    result = a.audit(record)
    assert record == before
    first, cached, missed, reset = result["calls"]
    assert first["visual_evidence"] == "confirmed" and first["new_fix"]
    assert first["actor_obs"][0] == 1. and cached["actor_obs"] is None
    assert cached["visual_evidence"] == "no_new_pair" and cached["cached_seen"]
    assert cached["last_fix"] == first["last_fix"] and not cached["new_fix"]
    assert cached["fix_age_ms"] == 250 and cached["model_age_ms"] == 0.
    assert missed["visual_evidence"] == "unconfirmed" and not missed["executor_seen"]
    assert missed["fix_age_ms"] == 400 and missed["model_age_ms"] == 150
    assert missed["segment"]["local_detour"] and missed["segment"]["reference"] is None
    assert missed["segment"]["request_matches_local"] is None
    assert result["counts"]["detours_without_pair_confirmation"] == 2
    assert "detour_only_with_estimate" not in result["counts"]
    assert reset["last_fix"] is reset["fix_age_ms"] is reset["model_age_ms"] is None
    assert reset["segment"]["relative"] is None and not reset["segment"]["local_detour"]
    assert result["used"] == 1 and result["sent_frames"] == 0
    json.dumps(result, allow_nan=False)


def test_independent_reference_only_at_tick_no_extrapolation(tmp_path):
    record = dict(live_record(), source="pi", boot="boot", run_id="round", clock="CLOCK_BOOTTIME")
    path = tmp_path/"reference.csv"
    lines = [",".join(HEADER)]
    for t, y in [(100, 1600), (150, 1600), (200, 1600), (300, 1000)]:
        lines.append(f"CLOCK_BOOTTIME,pi,round,boot,{t*a.MS},0,1200,{y},0,reference_only")
    path.write_text("\n".join(lines), encoding="utf-8")
    out = a.audit(record, csv=path)
    first, second, third, _ = [call["segment"] for call in out["calls"]]
    assert first["local_detour"] and not first["reference"]["would_detour"]
    assert second["reference"]["would_detour"] and third["reference"] is None
    assert out["counts"]["reference_segments"] == 2
    assert out["counts"]["detour_only_with_estimate"] == 1
    with pytest.raises(ValueError):
        a.audit(dict(record, boot="other"), csv=path)
    with pytest.raises(ValueError):
        a.audit(record, probe=True)


def test_decision_uses_an_older_fix_than_the_new_pair():
    r = live_record()
    first, newer = r["rows"][:2]
    newer.update(observation=dict(exposure_ns=dict(front=200*a.MS, rear=200*a.MS),
                                 ready_ns=275*a.MS, fix=None))
    hit = first["policy_use"]["fix"]
    first.update(policy_execution=None, action="stop", reason="pose_timeout", ages_s=None,
                 policy_use=None)
    camera, _ = receipt(newer["observation"]["exposure_ns"], 275*a.MS, 300*a.MS, None)
    newer.update(policy_use=dict(camera=camera, fix=hit), ages_s=dict(camera=.1, radar=.25))
    newer["policy_execution"].update(call=0, reused_selection=False, request_changed=None)
    r.update(golden=False, deadline_ns=120*a.NS, rows=[first, newer, r["rows"][-1]], fresh=2)
    item, = a.audit(r)["calls"]
    assert item["visual_evidence"] == "unconfirmed" and item["new_fix"]
    assert item["fix_age_ms"] == 250 and not item["cached_seen"]


def test_finite_segment_projection_and_executor_age_boundary():
    assert a.relative([10, 0], [10, 40], [40, 80]) == dict(
        delta_mm=[30, 80], along_mm=80., cross_mm=-30., segment_distance_mm=50.)
    ex = live_record()["rows"][0]["policy_execution"]
    car, kin = a.inputs(ex, 0)
    kin[4] = 1.5
    # The network can still see this memory at 1.5 s, the local detour cannot.
    ex["route_input"]["kin_xyva"] = kin
    a.inputs(ex, 0)
    segment = a.locked_route(ex, 0, car, kin, [1200., 1000.], [.65, 0.])
    assert not segment["local_detour"] and segment["reference"]["would_detour"]
    assert segment["request_matches_local"]
    ex["route_input"].update(phase=6, remaining_mm=[])
    assert a.locked_route(ex, 0, car, kin) is None


@pytest.mark.parametrize("fault", ["legacy", "actor", "position", "phase", "identity", "recycle"])
def test_changed_evidence_rejected(fault):
    r = live_record()
    first = r["rows"][0]
    ex = first["policy_execution"]
    if fault == "legacy":
        del r["route_trace_version"]
    elif fault == "actor":
        ex["forward"]["opponent_obs"][1] *= -1
    elif fault == "position":
        ex["route_input"]["car_v2"][2] += 1
    elif fault == "phase":
        ex["route_input"]["phase"] += 1
    elif fault == "identity":
        first["policy_use"]["fix"]["exposure_ns"] += 1
    else:
        r["rows"][2]["policy_execution"]["route_input"]["car_v2"] = ex["route_input"]["car_v2"]
    with pytest.raises(ValueError):
        a.audit(r)


class FakeHead:
    def step(self):
        return self.sess.run(None, input_feed={"obs": np.zeros((1, 122), np.float32)})


class FakeSession:
    def __init__(self, fail):
        self.fail = fail

    def run(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError("session failed")
        return 10, True


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="checks immediate CPython refcounts")
@pytest.mark.parametrize("fail", [False, True])
def test_proxy_drops_session_without_cyclic_gc(fail):
    head = FakeHead()
    head.sess = FakeSession(fail)
    ref = weakref.ref(head.sess)
    bot = SimpleNamespace(onnx_single=head, skills=a.SkillLibraryCPU(0), mode_kind="onnx",
                          name="fixture", tick_count=0, _last_skill=10)
    trace = PolicyTrace(trace_route=True)
    trace.reset()

    def invoke():
        head.step()
        return dict(vx_m_s=0., vy_m_s=0.)

    enabled = gc.isenabled()
    gc.disable()
    try:
        try:
            trace.observe(bot, invoke)
        except RuntimeError as error:
            assert fail and str(error) == "session failed"
        else:
            assert not fail
        assert head.sess is ref() and "step" not in vars(head)
        del head.sess
        assert ref() is None
    finally:
        if enabled:
            gc.enable()


def test_inference_fixed_clock_identical_actions_and_skew():
    import cv2
    from . import closed_loop as replay
    cv2.setNumThreads(1)
    options = dict(lag_ms=75., alternate=True, timed_gold=True, front_lead_ms=20.)
    with replay.models() as models:
        baseline = replay.demo(models, **options)
        traced = replay.demo(models, **options, trace_route=True)
    for plain, record in zip(baseline, traced, strict=True):
        assert "route_trace_version" not in plain and record["route_trace_version"] == 1
        for x, y in zip(plain["rows"], record["rows"], strict=True):
            assert x == {k:v for k,v in y.items() if k != "policy_execution"}
        assert all(plain[k] == record[k] for k in ("heartbeat", "heartbeat_ready"))
        report = a.audit(json.loads(json.dumps(record)))
        assert report["used"] > 0 and report["counts"]["cached_seen"] == 0
        first = next(c for c in report["calls"] if c["new_fix"])
        assert first["fix_age_ms"] == 120 and first["fix_views"] == ["front"]
        if record["golden"]:
            assert first["model_age_ms"] == pytest.approx(120., abs=.001)
        assert all(c["last_fix"] is None or c["last_fix"]["exposure_ns"] <= c["tick_ns"]
                   for c in report["calls"])


def test_inference_live_shadow_cache_and_reference(tmp_path):
    import cv2
    from . import closed_loop as replay
    from .live_shadow import LiveShadow
    cv2.setNumThreads(1)
    motion, *rig = replay.synthetic(tmp_path)
    cfg = replay.session.load(tmp_path)
    clock = [motion["start_ns"]]
    with replay.models() as models:
        live = LiveShadow(*rig, models, team="red", golden=True, alternate=True, trace_route=True,
                          synthetic_clock=lambda:clock[0])
        live.begin()
        for i in range(6):
            t = motion["start_ns"]+i*replay.STEP_NS
            clock[0] = t
            live.pose(t, 450., 1000., 0.)
            assert live.poll()
            if i >= 4:
                continue
            clock[0] = t+60*a.MS
            live.pose(t+50*a.MS, 450., 1000., 0.)
            for event in cfg["events"][2*i:2*i+2]:
                profile = cfg["profiles"][event["camera"]]
                img = replay.session.load_image(tmp_path/event["image"], profile["size"])
                assert live.image(event, profile, img)
            assert live.process()
        record = live.finish()
    assert all("request_m_s" not in row for row in record["rows"])
    result = a.audit(record, probe=True)
    final = result["calls"][-1]
    assert final["cached_seen"] and final["fix_age_ms"] == 250 and final["model_age_ms"] == 0.
    assert result["scope"] == "shadow_no_gates" and result["sent_frames"] == 0
