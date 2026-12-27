"""Finite-pool, symmetric double oracle for the feint self-play league.

References
----------
Lanctot et al., NeurIPS 2017, A Unified Game-Theoretic Approach to
Multiagent Reinforcement Learning (PSRO).
https://proceedings.neurips.cc/paper_files/paper/2017/hash/3323fe11e9595c09af38fe67567a9394-Abstract.html
https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/psro_v2/psro_v2.py
https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/lp_solver.py

This specialization enumerates best responses from the pre-evaluated pool.
It trains no new policy network. Only the small matrix of game averages is
transferred to the host for HiGHS, independent of the rollout backend.
"""
from numbers import Integral

import numpy as np
from scipy.optimize import linprog
import torch


def _restricted_nash(game: np.ndarray) -> np.ndarray:
    """A skew-symmetric zero-sum game has value 0. Find x with A @ x <= 0."""
    k = len(game)
    if k == 1:
        return np.ones(1)
    result = linprog(
        np.zeros(k), A_ub=game, b_ub=np.zeros(k),
        A_eq=np.ones((1, k)), b_eq=[1.0], bounds=(0.0, 1.0),
        method="highs", options={"primal_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Restricted Nash solve failed: {result.message}")
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def solve(payoffs: torch.Tensor, seed_index: int = 0) -> dict:
    """Return a JSON-safe equilibrium and the complete response sequence.

    Both axes must use the same policies in the same order. P[i,j] is the
    row player's mean points (win=1, draw=0.5, loss=0), with comparable
    sampling in both directions. An invalid game must be removed upstream.
    Symmetrization averages P[i,j] and 1-P[j,i], including both seats.
    Exploitability is the unilateral point gain over 0.5 within this matrix.
    At equilibrium multiple pure best responses may tie.
    """
    if not isinstance(payoffs, torch.Tensor) or not payoffs.is_floating_point():
        raise TypeError("payoffs must be a floating-point tensor")
    if payoffs.ndim != 2 or payoffs.shape[0] != payoffs.shape[1] or not len(payoffs):
        raise ValueError("expected a nonempty square matrix")
    k = len(payoffs)
    if (isinstance(seed_index, bool) or not isinstance(seed_index, Integral)
            or not 0 <= seed_index < k):
        raise ValueError("seed_index must be a valid policy index")
    raw = payoffs.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("expected finite point averages in [0,1]")
    game = (raw - raw.T) * 0.5
    pool = [int(seed_index)]
    history = []
    while True:
        x = np.zeros(k)
        x[pool] = _restricted_nash(game[np.ix_(pool, pool)])
        gains = game @ x
        br = int(gains.argmax())
        gap = max(float(gains[br]), 0.0)
        history.append(dict(pool=pool.copy(), mixture=x.tolist(),
                            best_response=br, exploitability=gap))
        if gap <= 1e-8:
            return dict(mixture=x.tolist(), best_response=br, exploitability=gap,
                        scores_against_mixture=(0.5 + gains).tolist(),
                        iterations=len(history), history=history)
        if br in pool:
            raise RuntimeError(f"Restricted Nash residual too large: {gap}")
        pool.append(br)
