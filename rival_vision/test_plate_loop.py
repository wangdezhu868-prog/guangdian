"""Replay only. Keep detection, estimated slots and future scoring labels distinct."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from . import plate_fusion as f, plate_loop as loop


ROOT = Path(__file__).resolve().parent / "results" / "plate_loop" / "matches"
CAR = np.array([1500., 1000., -1., -1., 0., 0., 0.], np.float32)
REGIONS = [[[100., 200.], [1400., 200.], [1400., 1800.], [100., 1800.]]]
MS = 1_000_000


def piece(x, team="red", kind="rook"):
    return dict(x=float(x), y=1000., team=team, kind=kind)


def packet(i, hits):
    return dict(ms=50 + 150*i, regions=REGIONS, pieces=hits)


def observations(items):
    return [(h["x"], h["y"], f.TEAM[h["team"]], f.pf.VALUES.get(h["kind"], 0), .1)
            for h in items]


def active(tracks):
    return (tracks[:, 4] >= 0) & (tracks[:, 5] >= .14)


class Camera:
    """A native MultiBelief with the two public methods wrapped during fusion."""
    side = 0

    def __init__(self):
        self.belief = f.MultiBelief(0)
        self.belief.regions = REGIONS

    def command(self, measurements, *, elapsed_s, fresh=True, dt=.15):
        return self.belief.update(CAR, measurements, fresh, dt_control=dt)


def step(adapter, bot, i, items):
    z = packet(i, items)
    adapter.observe(z, CAR[:2])
    return bot.command(observations(items), elapsed_s=(z["ms"] + 100)/1000)


def test_correction_preserves_native_slot_indices_and_consumes_each_fix_once():
    # Horse and cannon are distinct kinds but carry the same value. Native
    # slots only know team/value. Do not upgrade two slots with one fix.
    tracks = f.MultiBelief(0).tracks.copy()
    for i, x, team in ((2, 720, 0), (5, 780, 0), (12, 855, 1), (21, 925, 0)):
        tracks[i] = [x, 1000, team, 3, .55, .72, 1., 3*(1-team), 3*team]
    tracks[21, 5] = .13
    original = tracks.copy()
    cues = [piece(753, kind="horse"), piece(853, "white", "cannon"),
            piece(930, kind="horse"), piece(717, kind="rook")]
    for seq in (cues, list(reversed(cues))):
        changed, count = f.push_routes.correct(tracks, seq)
        assert count == 2
        expected = original.copy()
        expected[5, 0], expected[12, 0] = 753., 853.
        np.testing.assert_array_equal(changed, expected)
        np.testing.assert_array_equal(tracks, original)
        assert not np.shares_memory(tracks, changed)


def test_rebuilding_all_slots_keeps_two_same_value_disks_and_their_real_ages():
    state = f.MultiBelief(0)
    prior = [piece(200), piece(600), piece(690, "white", "horse")]
    tr, summary = f.cohort(CAR, prior, [100, 250, 700], .15, REGIONS, state)
    assert active(tr).sum() == 3 and summary[4] == 3
    assert summary[0] == pytest.approx(5*np.exp(-.1/16))
    same_value = [piece(600, kind="horse"), piece(671, kind="cannon")]
    tr, summary = f.cohort(CAR, same_value, [100, 850], .15, REGIONS, state)
    rows = tr[active(tr)]
    np.testing.assert_array_equal(rows[:, :4], [[600, 1000, 0, 3], [671, 1000, 0, 3]])
    np.testing.assert_allclose(rows[:, 4], [.1, .85])
    np.testing.assert_allclose(rows[:, 5], np.exp(-np.array([.1, .85])/16))
    assert summary[0] == 0 and summary[3] == 1 and summary[4] == 2
    tr, summary = f.cohort(CAR, [], [], .15, REGIONS, state)
    assert not active(tr).any() and summary[4] == 0
    for invalid in ([0], [4001], []):
        with pytest.raises(ValueError):
            f.cohort(CAR, [piece(800)], invalid, .15, REGIONS, state)


def test_refresh_requires_matching_kind_colour_and_a_single_assignment():
    labels = [piece(600, kind="horse"), piece(668, kind="horse"), piece(800, "white", "rook")]
    xy = f.pm.points(labels)
    last = [50]*3
    assert f.refresh(xy, labels, packet(1, [piece(604, kind="cannon"),
                                          piece(668, kind="unknown"), piece(800)]), last) == []
    assert last == [50, 50, 50]
    assert f.refresh(xy, labels, packet(2, [piece(662, kind="horse")]), last) == [1]
    assert last == [50, 350, 50]
    assert not f.refresh(xy, labels, packet(3, []), last)
    assert f.pc.evidence(labels, labels) == (1, 0)


def test_memory_propagation_is_not_an_observation_or_a_native_slot_append():
    adapter, bot = f.Fusion("cohort"), Camera()
    a = piece(900, kind="horse")
    with adapter.install(bot):
        for i, items in enumerate(([a], [], [], [piece(900, kind="cannon")], [a])):
            tr, summary = step(adapter, bot, i, items)
            age = (100, 250, 400, 550, 100)[i]
            assert adapter.events[-1]["ages_ms"] == [age]
            assert adapter.events[-1]["confirmed"] == ([0] if i in (0, 4) else [])
            assert active(tr).sum() == 1 and summary[4] == 1
            row, = tr[active(tr)]
            assert row[4] == pytest.approx(age / 1000)
            if i == 2:
                assert not active(bot.belief.tracks).any()  # two covered misses
            assert adapter.pending is adapter.now is None
    assert "command" not in vars(bot) and "update" not in vars(bot.belief)


@pytest.mark.parametrize("arm", f.ARMS)
def test_empty_first_frame_defers_to_the_native_estimate(arm):
    adapter, bot = f.Fusion(arm), Camera()
    with adapter.install(bot):
        for i, hits in enumerate(([], [piece(820)], [piece(840), piece(960)])):
            tr, summary = step(adapter, bot, i, hits)
            np.testing.assert_array_equal(tr, bot.belief.tracks)
            np.testing.assert_array_equal(summary, bot.belief.summary)
            assert active(tr).sum() == len(hits)


def test_fallback_is_latched_and_empty_frame_cannot_revive_unseen_members():
    adapter, bot = f.Fusion("cohort"), Camera()
    labels = [piece(600), piece(760, kind="king"), piece(920, "white")]
    with adapter.install(bot):
        step(adapter, bot, 0, labels)
        tr, _ = step(adapter, bot, 1, [dict(z, y=1040.) for z in labels])
        assert adapter.events[-1]["conflicts"] == 3 and active(tr).sum() == 3
        tr, _ = step(adapter, bot, 2, [])
        assert not active(tr).any() and adapter.events[-1]["ages_ms"] == []
        assert [e["fallback"] for e in adapter.events] == [False, True, True]


@pytest.mark.parametrize("kind", ["two_packets", "bad_ms", "bad_now", "missing",
                                  "stale", "dt", "coverage", "observation", "age"])
def test_invalid_camera_pair_rejected_and_wrapper_restored(kind):
    adapter, bot = f.Fusion("xy"), Camera()
    z = packet(0, [piece(850)])
    meas = observations(z["pieces"])
    if kind == "bad_ms":
        z["ms"] += 1
    if kind == "coverage":
        bot.belief.regions = []
    if kind == "observation":
        meas = observations([piece(850, "white")])
    if kind == "age":
        meas = [(*meas[0][:4], .095)]
    with pytest.raises(ValueError):
        with adapter.install(bot):
            if kind != "missing":
                adapter.observe(z, CAR[:2])
            if kind == "two_packets":
                adapter.observe(z, CAR[:2])
            bot.command(meas, elapsed_s=.151 if kind == "bad_now" else .15,
                        fresh=kind != "stale", dt=.14 if kind == "dt" else .15)
    assert not adapter.events and adapter.now is None
    assert "command" not in vars(bot) and "update" not in vars(bot.belief)


def read(layout, arm):
    return json.loads((ROOT / f"{layout}_{arm}.json").read_bytes())


def test_old_prefix_includes_the_terminal_held_command_and_its_actual_motion():
    for case in loop.CHECK:
        old = json.loads((loop.STOCK / f"{case}.json").read_bytes())
        data = read(case, "stock")
        loop.compare_prefix(data, old)
        k = old["ticks"] - 1
        previous = old["record"]["moving_samples"][k]
        extended = data["record"]["moving_samples"][k]
        assert previous["exposure"] is None and extended["exposure"] is not None
        assert previous["cmd"] == extended["cmd"] and previous["motion"] == extended["motion"]
        assert old["reference"]["snapshots"] == data["reference"]["snapshots"][:2*(k+1)]
        extended["motion"]["sampled_body"][-1][0] += 1
        with pytest.raises(ValueError):
            loop.compare_prefix(data, old)


def test_replay_all_twelve_arms_and_reconcile_decisions_scores_and_clocks():
    # Rebuild portable inputs, camera timestamps and MuJoCo through the last
    # interval. No detector, policy inference, generation, or file writing.
    report = loop.run(ROOT)
    assert report == json.loads((ROOT / "summary.json").read_bytes())
    assert report["source"] == "synthetic" and report["sent_frames"] == 0
    assert report["ticks"] == 27 and len(report["results"]) == 4
    expected = {
        # impact, first red, first white, red end, fallback, fresh, exact values
        "partial": (775, 3780, 3575, 4, 3450, 12, (71, 100, 204)),
        "close": (410, 3560, 3350, 4, 900, 11, (71, 100, 105)),
        "gaps": (780, 3535, 3325, 5, 3750, 11, (63, 103, 234)),
        "wide": (1380, None, 3890, 0, 3450, 17, (65, 81, 140)),
    }
    assert set(report["results"]) == set(expected)
    for case, (hit, red, white, final, fallback, fresh, values) in expected.items():
        stats = report["results"][case]
        assert set(stats["arms"]) == {"stock", "xy", "cohort"}
        common = [ms for ms in range(150, 4050, 150) if ms - 100 > hit and (red is None or ms < red)]
        assert common == stats["common_ms"]
        stock = read(case, "stock")
        for arm, correct in zip(("stock", "xy", "cohort"), values, strict=True):
            raw = (ROOT / f"{case}_{arm}.json").read_bytes()
            data = json.loads(raw)
            rec, events = data["record"], data["fusion"]["events"]
            fact = stats["arms"][arm]
            assert fact["input_sha256"] == sha256(raw).hexdigest()
            assert (fact["first_contact_ms"], fact["first_red_ms"], fact["first_white_ms"],
                    fact["red_at_end"], fact["fallback_ms"], fact["fresh"]) == (
                        hit, red, white, final, fallback, fresh)
            assert fact["common"]["value"] == correct and fact["common"]["n"] == len(common)*14
            assert rec["moving_samples"] == stock["record"]["moving_samples"]
            assert data["packets"] == stock["packets"] and data["frames"] == stock["frames"]
            assert data["reference"] == stock["reference"]
            assert len(data["packets"]) == len(events) == len(rec["commit_heads"]) == 26
            assert len(data["frames"]) == 52 and data["reference"]["snapshots"][-1]["ms"] == 4050
            assert rec["moving_samples"][-1]["exposure"] is None
            first_change = None
            for i, (event, pkt) in enumerate(zip(events, data["packets"], strict=True), 1):
                now = 150*i
                row = rec["rows"][i]
                exposure = rec["moving_samples"][i-1]["exposure"]
                assert pkt["ms"] == now-100 and event["ms"] == now
                assert event["fallback"] == (now >= fallback)
                assert row["tick_ns"] - exposure["sensor_ns"] == 100*MS
                assert row["tick_ns"] - row["observation"]["ready_ns"] == 15*MS
                assert set(row["observation"]["exposure_ns"].values()) == {exposure["sensor_ns"]}
                assert rec["commit_heads"][i-1]["now_s"] == pytest.approx(now / 1000)
                plan = row["policy_execution"]["plan"]
                baseline = stock["record"]["rows"][i]["policy_execution"]["plan"]
                assert plan["car_v2"] == baseline["car_v2"]
                tracks = np.asarray(plan["tracks"], np.float32)
                original = np.asarray(baseline["tracks"], np.float32)
                assert tracks.shape == original.shape == (32, 9)
                assert event["offered_slots"] == active(tracks).sum()
                assert event["native_slots"] == active(original).sum()
                if not np.array_equal(tracks, original) and first_change is None:
                    first_change = now
                if arm == "xy":
                    np.testing.assert_array_equal(tracks[:, 2:], original[:, 2:])
                    shifted = (tracks[:, :2] != original[:, :2]).any(axis=1)
                    assert shifted.sum() <= event["paired"] <= active(original).sum()
                    assert active(original)[shifted].all() and plan["summary"] == baseline["summary"]
                elif arm == "cohort":
                    assert plan["summary"][4] == (tracks[:, 4] >= 0).sum()
                    assert event["offered_slots"] <= len(event["ages_ms"])
            if arm != "stock":
                delta = fact["vs_stock"]
                assert first_change == delta["first_ms"]["tracks"] and first_change is not None
                assert not {"request", "sampled", "smoothed", "images"} & delta["first_ms"].keys()
                assert delta["max_decision_separation_mm"] == 0
