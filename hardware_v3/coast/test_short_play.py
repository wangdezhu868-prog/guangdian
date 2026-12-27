"""Offline boundary and trajectory checks for the short return comparison."""
import numpy as np
import pytest

from hardware_v3.coast import short_play as play


@pytest.fixture(scope="module")
def model():
    return play.field()


def test_strict_entry_and_existing_score():
    assert play.inside(.240, 1.)
    for xy in ((.0335, 1.), (.3665, 1.), (.240, .7335), (.240, 1.2665)):
        assert not play.inside(*xy)
    assert play.marginal_score(True, False, True) == -4
    assert play.marginal_score(False, False, True) == -5
    assert play.marginal_score(True, True, True) == 1
    assert play.marginal_score(False, False, False) == 0


def test_transient_return_is_not_ready():
    assert play.stable_suffix_ms([True]*40 + [False] + [True]*19) is None
    assert play.stable_suffix_ms([True]*40 + [False] + [True]*20) == 210


def test_early_brake_needs_measured_approach():
    assert not play.can_reverse(.580, None)
    assert not play.can_reverse(.580, .580)
    assert not play.can_reverse(.580, .570)
    assert play.can_reverse(.580, .677)
    assert not play.can_reverse(.610, .707)
    assert play.can_reverse(.539, .539)


def test_same_start_and_momentum(model):
    a = play.setup(model, 200, "short", True, False)
    b = play.setup(model, 200, "short", True, True)
    np.testing.assert_array_equal(a.qpos, b.qpos)
    assert np.all(a.qvel == 0.) and b.qvel[4] < 0
    np.testing.assert_allclose(b.qvel[:2]*model.body_mass[1]+b.qvel[4:6]*model.body_mass[3],
                               [0., 0.], atol=1.e-12)


def test_release_conforms_to_free_slide(model):
    settings = dict(dist_mm=200, mu=.32, error="center", occupied=False, station="forward")
    result = play.trial(model, **settings, release=True)
    expected_mm = 600 - 1000*1.45**2/(2*.32*9.81)
    # Semi-implicit stepping loses approximately half of a 5ms interval.
    assert abs(result["final_piece_mm"][0]-expected_mm) < 5.
    assert result["net"] == 1 and not result["recontact"]
    assert result["first_in_ms"] < result["settled_ms"] <= result["both_ms"]
    fixed = play.trial(model, **settings, release=False)
    assert "plate" in fixed["contacts"] and fixed["net"] == 1
    settings["occupied"] = True
    hit = play.trial(model, **settings, release=True)
    assert "pair" in hit["contacts"]


def test_failed_score_excluded_only_from_time_comparison():
    def arm(net, t):
        return dict(net=net, both_ms=t, contacts=[], recontact=False)
    rows = [dict(fixed=arm(1, 820), release=arm(1, 650)),
            dict(fixed=arm(1, 820), release=arm(-4, 250)),
            dict(fixed=arm(1, 820), release=arm(None, None))]
    s = play.summarize(rows)
    assert s["pairs"] == 3 and s["both_completed"] == 1
    assert s["release"]["net_points_if_all_settled"] is None
    assert s["release"]["rook_lost"] == 1
    assert s["median_saved_ms_at_150"] == 20
    assert s["faster_with_setup"] == {"0": 1, "150": 1, "300": 0}


def test_robust_window_and_no_remote_guess(model):
    from hardware_v3.coast.release_window import window
    assert window(200)["nominal"] is None and window(300)["nominal"] is None
    for mu,off,scale,angle in ((.4,15,.92,-4),(.24,-15,1.08,0)):
        params=dict(dist_mm=100,mu=mu,error="center",occupied=False,station="forward",
                    variation=(off,scale,angle,window(100)["nominal"]),release=True)
        r=play.trial(model,**params)
        assert r["net"]==1 and 43.5<r["final_piece_mm"][0]<356.5
        assert not r["recontact"] and "wall" not in r["contacts"]
    with pytest.raises(ValueError):
        window(400)
