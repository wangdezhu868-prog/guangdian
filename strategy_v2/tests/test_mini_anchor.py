"""Run the actual Warp evaluation and reduction kernels on CPU only."""
import numpy as np
import pytest
import warp as wp

from strategy_v2.mini_anchor import AnchorSkillLibraryCPU
from strategy_v2.portable.belief import BELIEF_DIM, BELIEF_SLOTS, SUMMARY_DIM
from strategy_v2.portable.skills import LOCAL_CANDS, N_SKILLS, SkillLibraryCPU
from strategy_v2.skills import SkillLibraryGPU


MIRRORS = [(0, False), (0, True), (1, False), (1, True)]


def _evaluate(side, flip, me, opp, pieces, *, golden=True, age=0.):
    def xy(x, y):
        return (3000 - x if side else x, 2000 - y if flip else y)

    op = xy(*opp) if opp else (-1., -1.)
    car = np.array([*xy(*me), *op, 0., 0., float(opp is not None)], dtype="f4")
    kin = np.array([*op, 0., 0., age if opp else 99., 0., 0., 0.], dtype="f4")
    tracks = np.zeros((BELIEF_SLOTS, BELIEF_DIM), dtype="f4")
    tracks[:, 4] = -1.
    summary = np.zeros(SUMMARY_DIM, dtype="f4")
    summary[3:5] = len(pieces)
    for slot, x, y, own in pieces:
        tracks[slot] = (*xy(x, y), side if own else 1 - side, 1., 0., 1., 0., own, not own)
    inputs = (car, tracks, summary, kin)
    saved = tuple(x.copy() for x in inputs)
    raw, repaired = SkillLibraryCPU(side), AnchorSkillLibraryCPU(side)
    for cpu in (raw, repaired):
        score, aff = cpu.evaluate(*inputs, 0., golden=golden)
        np.testing.assert_array_equal(score, cpu.best_score)
        np.testing.assert_array_equal(aff, cpu.best_aff)
        for before, after in zip(saved, inputs):
            np.testing.assert_array_equal(before, after)
    for skill in set(range(N_SKILLS)) - ({6, 11} if golden else {6}):
        for key in ("best_aff", "best_score", "best_route", "best_pphase"):
            np.testing.assert_array_equal(getattr(raw, key)[skill], getattr(repaired, key)[skill])

    wp.init()
    with wp.ScopedDevice("cpu"):
        ref = SkillLibraryGPU(1, device="cpu")
        batch = [wp.array(np.stack((x, x))[None], dtype=float) for x in inputs]
        # SkillLibraryGPU.evaluate launches _eval_skill_candidates followed
        # by _reduce_skills, without replacing either with a Python replica.
        ref.evaluate(*batch, wp.zeros(1, dtype=int), wp.full(1, 1, dtype=int), golden=golden)
        valid = ref.cand_aff.numpy()[0, side, :, 0].copy().reshape(N_SKILLS, LOCAL_CANDS)
        np.testing.assert_array_equal(valid.max(axis=1), ref.best_aff.numpy()[0, side, :, 0])
        for skill in (1, 6, 10, 11):
            np.testing.assert_allclose(repaired.best_aff[skill], ref.best_aff.numpy()[0, side, skill],
                                       atol=1e-5, rtol=1e-5)
            if valid[skill].any():
                assert repaired.best_score[skill] == pytest.approx(
                    ref.best_score.numpy()[0, side, skill], abs=1e-5, rel=1e-5)
                np.testing.assert_allclose(repaired.best_route[skill],
                                           ref.best_route.numpy()[0, side, skill].reshape(6, 2),
                                           atol=1e-4, rtol=0.)
                assert repaired.best_pphase[skill] == ref.best_pphase.numpy()[0, side, skill]
    return raw, repaired, valid


@pytest.mark.parametrize("side,flip", MIRRORS)
@pytest.mark.parametrize("golden,common", [(True, False), (True, True), (False, True)])
def test_farther_anchor_survives_race_in_either_order(side, flip, golden, common):
    if common:
        # Both intercept and spoil pass the second anchor's proximity test.
        me, opp, x, far_y, slots = (1520, 635), (2360, 850), 2030, 1020, (4, 27)
        affected = (6, 11) if golden else (6,)
    else:
        # The original gold_spoil counterexample.
        me, opp, x, far_y, slots = (1400, 635), (2400, 850), 2000, 1090, (0, 1)
        affected = (11,)
    for permutation in (slots, slots[::-1]):
        first, second = permutation
        pieces = [(first, x, 850, False), (second, x, far_y, False)]
        raw, repaired, valid = _evaluate(side, flip, me, opp, pieces, golden=golden)
        for skill in affected:
            # Mirror Y swaps the intended sign from +Y (variant 1) to -Y (0).
            assert np.flatnonzero(valid[skill]).tolist() == [second + (0 if flip else 32)]
            assert bool(raw.best_aff[skill, 0]) == (second < first)
            assert repaired.best_aff[skill, 0] == 1.
        if not golden:
            assert not valid[11].any()


@pytest.mark.parametrize("me,opp,age", [
    ((1050, 635), (2360, 850), 0.),  # too late even for the farther anchor
    ((1520, 635), (2230, 850), 0.),  # push strip blocked
    ((1520, 635), (2360, 850), 2.),  # expired filter
    ((1520, 635), None, 0.),
])
def test_retry_cannot_bypass_rejections(me, opp, age):
    pieces = [(4, 2030, 850, False), (27, 2030, 1020, False)]
    raw, repaired, valid = _evaluate(0, False, me, opp, pieces, age=age)
    for skill in (6, 11):
        assert not valid[skill].any()
        assert raw.best_aff[skill, 0] == repaired.best_aff[skill, 0] == 0.


@pytest.mark.parametrize("side,flip", MIRRORS)
@pytest.mark.parametrize("y,vertical", [(674., True), (675., False), (700., False), (733.5, False)])
def test_stock_blitz_outer_goal_band_boundary(side, flip, y, vertical):
    # Document the current horizontal-first branch. This experiment must not
    # silently change skill 10, and skill 1 remains an independent alternative.
    raw, repaired, valid = _evaluate(side, flip, (1450, 1000), None, [(7, 190, y, True)])
    assert valid[1].any()
    assert np.flatnonzero(valid[10]).tolist() == ([39] if vertical else [])
    assert bool(raw.best_aff[10, 0]) == bool(repaired.best_aff[10, 0]) == vertical


@pytest.mark.parametrize("side,flip", MIRRORS)
def test_anchor_cut_can_survive_when_full_strip_is_blocked(side, flip):
    pieces = [(3, 1000, 1000, True), (18, 2000, 1000, False)]
    for opp, expected in ((None, [3, 35]), ((1710, 1000), [35])):
        _, _, valid = _evaluate(side, flip, (1550, 500), opp, pieces)
        assert np.flatnonzero(valid[10]).tolist() == expected
