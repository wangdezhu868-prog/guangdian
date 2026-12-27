"""Phase 4: Policy-Space Response Oracles (PSRO) Game-Theoretic Self-Play League
& Online Deep BPR+ Portfolio Synthesizer.

Grounded in:
  - Policy-Space Response Oracles (Lanctot et al., NeurIPS 2017; OpenSpiel)
  - Deep Bayesian Policy Reuse+ (Zheng et al., NeurIPS 2018)

Iteratively evaluates empirical payoff matrices on GPU (color-swapped paired
layouts), computes exact minimax Nash Equilibrium via HiGHS LP, trains new
Approximate Best-Response (BR) GRU-PPO policies on GPU, and synthesizes a
compact deployable PSRO x Deep BPR+ portfolio bundle (ONNX + JSON).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.optimize import linprog

from strategy_v2.match_runner import MatchRunner
from strategy_v2.opponent_model import ARCHETYPES
from strategy_v2.policy_net import export_onnx, load_checkpoint
from strategy_v2.ppo_hrl import PPORunner


# Mapping from our 6 online opponent archetypes to representative benchmark opponents in the PSRO pool.
ARCHETYPE_REPRESENTATIVES = {
    "rusher": ("legacy_direct", "v2_combo_scorer"),
    "raider_poacher": ("legacy_raid", "legacy_poach", "v2_exile_raider"),
    "exile_sweeper": ("legacy_sweep",),
    "interceptor": ("legacy_intercept", "v2_tempo_disruptor"),
    "guard_camper": ("legacy_guard", "v2_shadow_defender"),
    "adaptive_switcher": ("legacy_switch_gate_race", "v2_hysteresis"),
}


def solve_zero_sum_nash(payoff: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact minimax Nash equilibrium for symmetric two-player zero-sum matrix M in [0, 1].

    Maximizes v subject to: M^T sigma >= v * 1, sum(sigma) = 1, sigma >= 0.
    """
    M = np.asarray(payoff, dtype=np.float64)
    K = M.shape[0]
    if K == 1:
        return np.array([1.0], dtype=np.float64), float(M[0, 0])
    # Variables x = [sigma_0, ..., sigma_{K-1}, v]; minimize -v.
    c = np.zeros(K + 1, dtype=np.float64)
    c[K] = -1.0
    # Inequality: -M^T sigma + v * 1 <= 0
    A_ub = np.hstack([-M.T, np.ones((K, 1), dtype=np.float64)])
    b_ub = np.zeros(K, dtype=np.float64)
    # Equality: sum(sigma) = 1
    A_eq = np.zeros((1, K + 1), dtype=np.float64)
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * K + [(0.0, 1.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Nash LP failed: {res.message}")
    sigma = np.clip(res.x[:K], 0.0, 1.0)
    sigma /= max(1e-12, sigma.sum())
    return sigma, float(res.x[K])


def compute_exploitability(payoff: np.ndarray, sigma: np.ndarray) -> float:
    """Approximate exploitability of meta-strategy sigma within empirical game M:
    max_i (M @ sigma)_i - 0.5 (>= 0). Zero at exact Nash equilibrium.
    """
    br_val = float(np.max(payoff @ sigma))
    return max(0.0, br_val - 0.5)


def evaluate_pair_matrix_gpu(
    runner: MatchRunner,
    specs: list[str],
    existing_matrix: dict[str, dict[str, float]],
    *,
    layouts: int = 6,
    seed_base: int = 6100000,
    save_cb=None,
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Fill all missing unordered pairs (i < j) in the empirical payoff matrix on GPU."""
    if layouts <= 0 or len(set(specs)) != len(specs):
        raise ValueError("PSRO needs at least one layout and unique policies")
    K = len(specs)
    jobs = []
    for i in range(K):
        for j in range(i + 1, K):
            si, sj = specs[i], specs[j]
            if si in existing_matrix and sj in existing_matrix[si]:
                continue
            for lay in range(layouts):
                seed = seed_base + lay
                jobs.append((i, j, 0, seed, (si, sj)))  # i=Red, j=White
                jobs.append((i, j, 1, seed, (sj, si)))  # j=Red, i=White

    if jobs:
        paired_points = {}
        first_game = None
        W = runner.n
        n_batches = (len(jobs) + W - 1) // W
        t_eval = monotonic()
        for b_idx, start in enumerate(range(0, len(jobs), W), 1):
            chunk = jobs[start:start + W]
            pad_n = W - len(chunk)
            seeds = [x[3] for x in chunk] + [seed_base] * pad_n
            pairs = [x[4] for x in chunk] + [chunk[-1][4]] * pad_n
            tb = monotonic()
            res = runner.play_matches(seeds, pairs, play_golden_on_tie=True)
            winners = res["final_winner"]
            valids = res["final_valid"]
            for idx, (i, j, swapped, _, _) in enumerate(chunk):
                # Each layout contributes both colors or neither, even if
                # the two games straddle a batch boundary.
                scores = paired_points.setdefault((i, j), [])
                winner = int(winners[idx])
                pts = 0.5 if winner < 0 else float(winner == swapped)
                if not swapped:
                    first_game = pts if valids[idx] else None
                elif first_game is not None and valids[idx]:
                    scores.append(0.5 * (first_game + pts))
            sample_p = f"{chunk[0][4][0][:16]}..{chunk[-1][4][1][:16]}"
            print(
                f"  [Eval {b_idx:02d}/{n_batches:02d}] valid={int(valids[:len(chunk)].sum())}/{len(chunk)} "
                f"batch={monotonic()-tb:.1f}s total={monotonic()-t_eval:.1f}s ({sample_p})",
                flush=True,
            )

        for (i, j), scores in paired_points.items():
            si, sj = specs[i], specs[j]
            if not scores:
                raise RuntimeError(f"No complete valid color pair for {si} vs {sj}")
            rate = sum(scores) / len(scores)
            existing_matrix.setdefault(si, {})[sj] = float(rate)
            existing_matrix.setdefault(sj, {})[si] = float(1.0 - rate)
        if save_cb is not None:
            save_cb(existing_matrix)

    M = np.full((K, K), 0.5, dtype=np.float64)
    for i in range(K):
        for j in range(K):
            if i != j:
                M[i, j] = existing_matrix[specs[i]][specs[j]]
    return M, existing_matrix


def build_bpr_bundle(
    out_dir: Path,
    names: list[str],
    specs: list[str],
    M: np.ndarray,
    nash: np.ndarray,
) -> Path:
    """Synthesize deployable PSRO x Deep BPR+ portfolio bundle (ONNX + JSON).

    Includes all V2-deployable neural policies plus v2_hysteresis as a structured member.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    def member_path(path):
        # Keep ONNX bundles relocatable, including across Windows and Linux.
        try:
            return Path(os.path.relpath(path.resolve(), out_dir.resolve())).as_posix()
        except ValueError:  # separate drives on Windows
            return str(path.resolve())

    portfolio_indices = []
    for idx, sp in enumerate(specs):
        if sp.startswith("nn:") or sp == "v2_hysteresis":
            portfolio_indices.append(idx)

    # Compute Nash-weighted rating and worst-case rating among deployable portfolio members.
    nash_scores = M @ nash
    port_names = [names[i] for i in portfolio_indices]
    port_entries = []
    for i in portfolio_indices:
        sp = specs[i]
        if sp.startswith("nn:"):
            ckpt = Path(sp[3:])
            onnx_p = ckpt.with_suffix(".onnx")
            if not onnx_p.is_file():
                pol, _ = load_checkpoint(ckpt, device="cpu")
                export_onnx(pol, onnx_p)
            port_entries.append({
                "name": names[i],
                "kind": "nn",
                "path": member_path(ckpt),
                "onnx_path": member_path(onnx_p),
                "nash_weight": float(nash[i]),
                "nash_score": float(nash_scores[i]),
            })
        else:
            port_entries.append({
                "name": names[i],
                "kind": "v2_mode",
                "mode": sp,
                "nash_weight": float(nash[i]),
                "nash_score": float(nash_scores[i]),
            })

    # Choose robust fallback member: highest minimax / Nash-expected score among deployable portfolio.
    robust_local = int(np.argmax([0.65 * nash_scores[i] + 0.35 * float(M[i].min()) for i in portfolio_indices]))

    # Choose Best-Response member for each of the 6 online opponent archetypes!
    spec_to_idx = {sp: idx for idx, sp in enumerate(specs)}
    arch_best = []
    arch_detail = {}
    for arch in ARCHETYPES:
        reps = [spec_to_idx[r] for r in ARCHETYPE_REPRESENTATIVES[arch] if r in spec_to_idx]
        if not reps:
            arch_best.append(robust_local)
            arch_detail[arch] = {
                "member": port_names[robust_local], "expected_rate": None,
                "selection": "no_representative_robust_fallback",
            }
            continue
        best_loc = robust_local
        best_val = -1.0
        for loc, global_i in enumerate(portfolio_indices):
            avg_vs_arch = float(np.mean([M[global_i, r] for r in reps]))
            if avg_vs_arch > best_val:
                best_val = avg_vs_arch
                best_loc = loc
        arch_best.append(best_loc)
        arch_detail[arch] = {
            "member": port_names[best_loc], "expected_rate": round(best_val, 4),
            "representatives": [names[r] for r in reps],
        }

    port_nash = np.array([nash[i] for i in portfolio_indices], dtype=np.float64)
    if port_nash.sum() > 1e-8:
        port_nash /= port_nash.sum()
    else:
        port_nash = np.zeros(len(portfolio_indices), dtype=np.float64)
        port_nash[robust_local] = 1.0

    bundle = {
        "version": 2,
        "portfolio_names": port_names,
        "portfolio_entries": port_entries,
        "nash_weights": [round(float(x), 5) for x in port_nash],
        "robust_member_idx": robust_local,
        "robust_member_name": port_names[robust_local],
        "archetypes": list(ARCHETYPES),
        "archetype_best_member": arch_best,
        "archetype_counter_detail": arch_detail,
        "exploit_threshold": 0.50,
        "full_league_names": names,
        "full_nash_weights": [round(float(x), 5) for x in nash],
        "full_payoff_matrix": [[round(float(v), 4) for v in row] for row in M],
    }
    bpath = out_dir / "bpr_bundle.json"
    tmp = bpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(bpath)
    return bpath


def run_psro_league(
    out_dir: Path,
    generalist_ckpt: Path,
    *,
    rounds: int = 3,
    br_updates: int = 16,
    eval_layouts: int = 6,
    nworld: int = 48,
    lidar_opponent: bool = True,
    seed_base: int = 6100000,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "psro_state.json"
    protocol = {
        "version": 2, "complete_color_pairs": True, "seed_base": seed_base,
        "eval_layouts": eval_layouts, "lidar_opponent": lidar_opponent,
        "br_updates": br_updates, "nworld": nworld,
        "generalist_sha256": hashlib.sha256(Path(generalist_ckpt).read_bytes()).hexdigest(),
    }

    base_population = [
        ("legacy_switch_gate_race", "legacy_switch_gate_race"),
        ("legacy_raid", "legacy_raid"),
        ("legacy_poach", "legacy_poach"),
        ("legacy_intercept", "legacy_intercept"),
        ("legacy_sweep", "legacy_sweep"),
        ("legacy_direct", "legacy_direct"),
        ("v2_hysteresis", "v2_hysteresis"),
        ("v2_exile_raider", "v2_exile_raider"),
        ("v2_stage_buzzer", "v2_stage_buzzer"),
        ("v2_tempo_disruptor", "v2_tempo_disruptor"),
        ("ppo_generalist", f"nn:{Path(generalist_ckpt).resolve()}"),
    ]

    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf8"))
        if st.get("protocol") != protocol:
            raise ValueError("Archived PSRO protocol differs or used legacy single-game scoring. Choose a new --out directory.")
        names = st["names"]
        specs = st["specs"]
        matrix_dict = st["matrix_dict"]
        completed_rounds = int(st["completed_rounds"])
        round_logs = st.get("round_logs", [])
        print(f"[PSRO] Resuming from round {completed_rounds}/{rounds} ({len(specs)} policies)", flush=True)
    else:
        names = [x[0] for x in base_population]
        specs = [x[1] for x in base_population]
        matrix_dict = {}
        completed_rounds = 0
        round_logs = []

    def _save_state(comp_rounds, mat_d):
        st_out = {
            "protocol": protocol,
            "names": names,
            "specs": specs,
            "matrix_dict": mat_d,
            "completed_rounds": comp_rounds,
            "round_logs": round_logs,
        }
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st_out, indent=2), encoding="utf8")
        tmp.replace(state_path)

    runner = MatchRunner(nworld=nworld, lidar_opponent=lidar_opponent)
    t0 = monotonic()

    M, matrix_dict = evaluate_pair_matrix_gpu(
        runner, specs, matrix_dict, layouts=eval_layouts, seed_base=seed_base,
        save_cb=lambda md: _save_state(completed_rounds, md),
    )
    nash, game_val = solve_zero_sum_nash(M)
    expl = compute_exploitability(M, nash)
    print(f"[PSRO Round 0] K={len(specs)} val={game_val:.4f} expl={expl:.4f}", flush=True)
    for nm, nw, ns in zip(names, nash, M @ nash):
        if nw > 0.01 or nm.startswith("v2_") or nm.startswith("ppo_"):
            print(f"   {nm:26s}  nash={nw:.3f}  vs_nash={ns:.3f}  worst={M[names.index(nm)].min():.3f}", flush=True)
    build_bpr_bundle(out_dir, names, specs, M, nash)

    ppo = PPORunner(nworld=nworld, lidar_opponent=lidar_opponent, lr=2.2e-4)

    for r in range(completed_rounds + 1, rounds + 1):
        # Smooth-Nash PSRO opponent mixture: 75% Nash equilibrium + 25% uniform population.
        mix_probs = 0.75 * nash + 0.25 * (1.0 / len(specs))
        opp_mix = [(sp, float(p)) for sp, p in zip(specs, mix_probs)]

        # Warm-start BR oracle from the best neural policy so far for fast specialization.
        nn_indices = [i for i, sp in enumerate(specs) if sp.startswith("nn:")]
        warm_idx = max(nn_indices, key=lambda i: float((M @ nash)[i]))
        warm_ckpt = Path(specs[warm_idx][3:])

        br_dir = out_dir / f"br_round_{r}"
        print(f"\n[PSRO Round {r}/{rounds}] Training Best-Response Oracle (warm={names[warm_idx]})...", flush=True)
        br_ckpt, _ = ppo.train(
            br_dir,
            updates=br_updates,
            opponent_mixture=opp_mix,
            init_checkpoint=warm_ckpt,
            seed_base=seed_base + r * 100000,
            dr_start_frac=0.35,
            golden_every=5,
            save_every=4,
            resume=True,
        )
        br_name = f"psro_br_{r}"
        br_spec = f"nn:{br_ckpt.resolve()}"
        if br_name not in names:
            names.append(br_name)
            specs.append(br_spec)

        M, matrix_dict = evaluate_pair_matrix_gpu(
            runner, specs, matrix_dict, layouts=eval_layouts, seed_base=seed_base,
        )
        nash, game_val = solve_zero_sum_nash(M)
        expl = compute_exploitability(M, nash)
        br_vs_prev_nash = float(M[-1, :-1] @ (mix_probs / mix_probs.sum()))
        log_entry = {
            "round": r,
            "wall_s": round(monotonic() - t0, 1),
            "population_size": len(specs),
            "nash_value": round(game_val, 5),
            "exploitability": round(expl, 5),
            "new_br_name": br_name,
            "new_br_vs_mix": round(br_vs_prev_nash, 4),
            "new_br_nash_weight": round(float(nash[-1]), 4),
            "new_br_worst_case": round(float(M[-1].min()), 4),
        }
        round_logs.append(log_entry)
        print(
            f"[PSRO Round {r} Done] {br_name}: vs_mix={br_vs_prev_nash:.3f} "
            f"nash_w={nash[-1]:.3f} worst={M[-1].min():.3f} expl={expl:.4f} ({log_entry['wall_s']}s)",
            flush=True,
        )

        _save_state(r, matrix_dict)
        build_bpr_bundle(out_dir, names, specs, M, nash)

    bpath = build_bpr_bundle(out_dir, names, specs, M, nash)
    print(f"[PSRO Complete] Synthesized deployable Deep BPR+ bundle: {bpath}", flush=True)
    return bpath


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("strategy_v2/results/psro_league"))
    p.add_argument("--generalist", type=Path, default=Path("strategy_v2/results/ppo_generalist/policy_best.pt"))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--br-updates", type=int, default=16)
    p.add_argument("--eval-layouts", type=int, default=6)
    p.add_argument("--nworld", type=int, default=48)
    p.add_argument("--no-lidar", action="store_true")
    a = p.parse_args()
    run_psro_league(
        a.out,
        a.generalist,
        rounds=a.rounds,
        br_updates=a.br_updates,
        eval_layouts=a.eval_layouts,
        nworld=a.nworld,
        lidar_opponent=not a.no_lidar,
    )


if __name__ == "__main__":
    main()
