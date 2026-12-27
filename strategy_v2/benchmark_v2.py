"""Phase 5 Unified Blind Verification & Sim-to-Real Stress Benchmark Suite.

Evaluates Stage 1 (v2_hysteresis), Stage 2 (ppo_generalist), Stage 3 (psro_bpr_meta),
and frozen historical champions (legacy_switch_gate_race, legacy_raid) across:
  1. Canonical Blind League (lidar_opponent=True, unseen seeds >= 7000000)
  2. No-LiDAR Camera-Only Ablation (lidar_opponent=False, apples-to-apples vs legacy)
  3. Dedicated 60s Golden Goal Shootout (win rate + time-to-first-goal)
  4. Domain-Randomized Sim-to-Real Stress Benchmark
  5. Direct Head-to-Head Champions Duel + Portable CPU Latency Audit

Produces JSON raw results and a Markdown report: strategy_v2/results/策略V2对比报告.md.
"""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.match_runner import MatchRunner
from strategy_v2.portable.bundle import resolve_member_path
from strategy_v2.skills import SKILL_NAMES


BLIND_OPPONENTS = (
    "legacy_direct",
    "legacy_poach",
    "legacy_intercept",
    "legacy_sweep",
    "legacy_raid",
    "legacy_switch_gate_race",
    "v2_exile_raider",
    "v2_stage_buzzer",
)


def layout_bootstrap_diff(pts_a, pts_b, n_boot: int = 2048, seed: int = 2026) -> dict:
    """Paired score difference on CUDA. Both colors must be valid for both arms.

    Each layout row contains adjacent red/white results per opponent. Resampling
    whole rows preserves color pairing and dependencies across opponents.
    """
    a = torch.as_tensor(pts_a, device="cuda", dtype=torch.float64)
    b = torch.as_tensor(pts_b, device="cuda", dtype=torch.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] % 2 or n_boot < 1:
        raise ValueError("Expected matching [layouts, 2 * opponents] arrays and positive draws")
    delta = (a - b).reshape(len(a), a.shape[1] // 2, 2)
    paired = torch.isfinite(delta).all(dim=2)
    counts = paired.sum(dim=1) * 2
    sums = torch.where(paired, delta.sum(dim=2), 0.0).sum(dim=1) * 100.0
    keep = counts > 0
    counts, sums = counts[keep], sums[keep]
    if not counts.numel():
        return dict(common_games=0, common_layouts=0, diff_pp=None, ci95=None)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    samples = torch.randint(len(counts), (n_boot, len(counts)), device="cuda", generator=generator)
    draws = sums[samples].sum(dim=1) / counts[samples].sum(dim=1)
    bounds = torch.quantile(draws, draws.new_tensor([0.025, 0.975]))
    return dict(common_games=int(counts.sum()), common_layouts=len(counts),
                diff_pp=round(float(sums.sum() / counts.sum()), 2),
                ci95=[round(x, 2) for x in bounds.tolist()])


def format_difference(result):
    if not result or result["ci95"] is None:
        return "无共同换边对"
    lo, hi = result["ci95"]
    return f"{result['diff_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def eval_candidate_vs_pool(
    runner: MatchRunner,
    cand_spec: str,
    opponents: tuple[str, ...],
    *,
    layouts: int,
    seed_base: int,
    lidar_opponent: bool,
    dr_config: DomainRandomizationConfig | None = None,
    dr_seed: int = 0,
):
    jobs = []
    for o_idx, opp in enumerate(opponents):
        for l_idx in range(layouts):
            s = seed_base + l_idx
            jobs.append((o_idx, l_idx, 0, s, (cand_spec, opp)))
            jobs.append((o_idx, l_idx, 1, s, (opp, cand_spec)))

    W = runner.n
    pts_grid = np.full((layouts, len(opponents) * 2), np.nan, dtype=np.float64)
    per_opp = {o: {"wins": 0, "losses": 0, "ties": 0, "invalid": 0, "gold": 0, "fouls": 0} for o in opponents}
    tot_switches = 0
    tot_valid = 0
    tot_fouls = 0
    tot_gold = 0
    skill_hist = np.zeros(len(SKILL_NAMES), dtype=np.int64)

    for start in range(0, len(jobs), W):
        chunk = jobs[start:start + W]
        pad_n = W - len(chunk)
        seeds = [x[3] for x in chunk] + [seed_base] * pad_n
        pairs = [x[4] for x in chunk] + [chunk[-1][4]] * pad_n
        res = runner.play_matches(
            seeds,
            pairs,
            play_golden_on_tie=True,
            lidar_opponent=lidar_opponent,
            dr_config=dr_config,
            use_default_dr=False,
            dr_seed=dr_seed,
        )
        for i, (o_idx, l_idx, swapped, _, _) in enumerate(chunk):
            opp_name = opponents[o_idx]
            c_side = 1 if swapped else 0
            if res["final_valid"][i] == 0:
                per_opp[opp_name]["invalid"] += 1
                continue
            tot_valid += 1
            w = int(res["final_winner"][i])
            pts = 1.0 if w == c_side else (0.0 if w == (1 - c_side) else 0.5)
            pts_grid[l_idx, o_idx * 2 + swapped] = pts
            if w == c_side:
                per_opp[opp_name]["wins"] += 1
            elif w == (1 - c_side):
                per_opp[opp_name]["losses"] += 1
            else:
                per_opp[opp_name]["ties"] += 1
            if res["did_gold"][i]:
                per_opp[opp_name]["gold"] += 1
                tot_gold += 1
            f_cnt = int(res["foul_counts"][i, c_side].sum())
            per_opp[opp_name]["fouls"] += f_cnt
            tot_fouls += f_cnt
            tot_switches += int(res["switches"][i, c_side])
            skill_hist += res["skill_usage"][i, c_side]

    wins = sum(v["wins"] for v in per_opp.values())
    losses = sum(v["losses"] for v in per_opp.values())
    ties = sum(v["ties"] for v in per_opp.values())
    inval = sum(v["invalid"] for v in per_opp.values())
    pr = (wins + 0.5 * ties) / max(1, tot_valid)
    opp_rates = {
        o: round((v["wins"] + 0.5 * v["ties"]) / max(1, v["wins"] + v["losses"] + v["ties"]), 4)
        for o, v in per_opp.items()
    }
    if not tot_valid or any(v["wins"] + v["losses"] + v["ties"] == 0 for v in per_opp.values()):
        raise RuntimeError(f"No valid match against at least one opponent: {cand_spec} {per_opp}")
    return {
        "valid": tot_valid,
        "points_by_layout": [[float(x) if np.isfinite(x) else None for x in row] for row in pts_grid],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "invalid": inval,
        "points_rate": round(pr, 4),
        "win_rate": round(wins / max(1, tot_valid), 4),
        "gold_games": tot_gold,
        "fouls_total": tot_fouls,
        "fouls_per_game": round(tot_fouls / max(1, tot_valid), 3),
        "switches_per_game": round(tot_switches / max(1, tot_valid), 2),
        "per_opponent_rate": opp_rates,
        "per_opponent_detail": per_opp,
        "worst_opponent_rate": round(min(opp_rates.values()), 4),
        "skill_usage": {SKILL_NAMES[k]: int(skill_hist[k]) for k in range(len(SKILL_NAMES))},
    }, pts_grid


def eval_golden_shootout(
    runner: MatchRunner,
    candidates: dict[str, str],
    baseline_spec: str,
    *,
    layouts: int,
    seed_base: int,
    lidar_opponent: bool,
):
    """Dedicated 60s Golden Goal head-to-head shootout vs baseline_spec."""
    results = {}
    W = runner.n
    for cname, cspec in candidates.items():
        if cspec == baseline_spec:
            continue
        jobs = []
        for l_idx in range(layouts):
            s = seed_base + l_idx
            jobs.append((l_idx, 0, s, (cspec, baseline_spec)))
            jobs.append((l_idx, 1, s, (baseline_spec, cspec)))
        wins = losses = ties = inval = 0
        win_times = []
        for start in range(0, len(jobs), W):
            chunk = jobs[start:start + W]
            pad_n = W - len(chunk)
            seeds = [x[2] for x in chunk] + [seed_base] * pad_n
            pairs = [x[3] for x in chunk] + [chunk[-1][3]] * pad_n
            res = runner._run_period(
                seeds, pairs, golden=True, lidar_opponent=lidar_opponent, use_default_dr=False
            )
            for i, (_, swapped, _, _) in enumerate(chunk):
                c_side = 1 if swapped else 0
                if res["valid"][i] == 0:
                    inval += 1
                    continue
                w = int(res["winner"][i])
                if w == c_side:
                    wins += 1
                    if res["gold_time"][i] > 0:
                        win_times.append(float(res["gold_time"][i]))
                elif w == (1 - c_side):
                    losses += 1
                else:
                    ties += 1
        valid = wins + losses + ties
        if not valid:
            raise RuntimeError(f"No valid golden game: {cname}")
        results[cname] = {
            "valid": valid,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "invalid": inval,
            "points_rate": round((wins + 0.5 * ties) / max(1, valid), 4),
            "median_win_time_s": round(float(np.median(win_times)), 2) if win_times else None,
        }
    return results


def eval_direct_duels(runner: MatchRunner, candidates: dict[str, str], *, layouts: int, seed_base: int, lidar_opponent: bool):
    names = list(candidates.keys())
    duels = {}
    W = runner.n
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            si, sj = candidates[ni], candidates[nj]
            jobs = []
            for l_idx in range(layouts):
                s = seed_base + l_idx
                jobs.append((l_idx, 0, s, (si, sj)))
                jobs.append((l_idx, 1, s, (sj, si)))
            pts_i = np.full((layouts, 2), np.nan)
            pts_j = np.full((layouts, 2), np.nan)
            wi = wj = ti = 0
            for start in range(0, len(jobs), W):
                chunk = jobs[start:start + W]
                pad_n = W - len(chunk)
                seeds = [x[2] for x in chunk] + [seed_base] * pad_n
                pairs = [x[3] for x in chunk] + [chunk[-1][3]] * pad_n
                res = runner.play_matches(seeds, pairs, play_golden_on_tie=True, lidar_opponent=lidar_opponent, use_default_dr=False)
                for k, (l_idx, swapped, _, _) in enumerate(chunk):
                    if res["final_valid"][k] == 0:
                        continue
                    i_side = 1 if swapped else 0
                    w = int(res["final_winner"][k])
                    pi = 1.0 if w == i_side else (0.0 if w == (1 - i_side) else 0.5)
                    pts_i[l_idx, swapped] = pi
                    pts_j[l_idx, swapped] = 1.0 - pi
                    if w == i_side:
                        wi += 1
                    elif w == (1 - i_side):
                        wj += 1
                    else:
                        ti += 1
            valid = wi + wj + ti
            boot = layout_bootstrap_diff(pts_i, pts_j)
            if not valid:
                raise RuntimeError(f"No valid game in direct duel: {ni} vs {nj}")
            duels[f"{ni} vs {nj}"] = {
                "valid": valid,
                "left_points_by_layout": [[float(x) if np.isfinite(x) else None for x in row] for row in pts_i],
                "left_wins": wi,
                "right_wins": wj,
                "ties": ti,
                "left_points_rate": round((wi + 0.5 * ti) / max(1, valid), 4),
                "diff_pp_and_ci95": boot,
            }
    return duels


def write_markdown_report(out_md: Path, report: dict):
    lines = [
        "# Strategy V2 深度视觉信念与博弈对抗策略盲测报告",
        "",
        f"- **盲测棋阵种子起点**：`{report['seed_base']}`（红白换边，差值只取共同完整换边对，按棋阵重采样 2,048 次估计 95% 区间）",
        f"- **物理与合规校验**：MuJoCo Warp GPU。冲撞、顶推、卡死是常规赛的模拟风险计数。待称重计半分。旧策略未接入 V2 技能切换计数",
        f"- **总耗时**：{report['wall_seconds']:.1f} 秒",
        "",
        "## 1. 标准物理盲测（开启 360° 二维雷达追车 + 四面局部视觉）",
        "",
        "| 策略路线 | 有效局 | 胜 / 负 / 待称重 | 总积分率 | 最难对手积分率 | 进金球局 | 风险计数/局 | 切换/局 | 较旧冠军 `switch_gate_race` 差值（百分点） |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    can = report["canonical_lidar"]
    diffs = report["canonical_lidar_vs_legacy_switch"]
    for cname, st in can.items():
        d = diffs.get(cname)
        d_str = "基线" if cname == "legacy_switch_gate_race" else (
            format_difference(d)
        )
        lines.append(
            f"| `{cname}` | {st['valid']} | {st['wins']} / {st['losses']} / {st['ties']} | "
            f"**{st['points_rate']*100:.1f}%** | {st['worst_opponent_rate']*100:.1f}% | "
            f"{st['gold_games']} | {st['fouls_per_game']:.3f} | {st['switches_per_game']:.1f} | {d_str} |"
        )

    lines += ["", "### 分对手盲测积分率（标准物理 + 雷达追车）", ""]
    opp_list = report["opponents"]
    lines.append("| 策略路线 | " + " | ".join(f"`{o}`" for o in opp_list) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(opp_list)) + "|")
    for cname, st in can.items():
        vals = " | ".join(f"{st['per_opponent_rate'][o]*100:.1f}%" for o in opp_list)
        lines.append(f"| `{cname}` | {vals} |")

    if "ablation_no_lidar" in report:
        lines += [
            "",
            "## 2. 关闭雷达追车消融盲测（纯四面局部相机，与本轮雷达组同棋阵、同自定位）",
            "",
            "| 策略路线 | 有效局 | 胜 / 负 / 待称重 | 总积分率 | 最难对手积分率 | 较旧冠军差值（百分点） |",
            "|---|---:|---|---:|---:|---|",
        ]
        ab = report["ablation_no_lidar"]
        ab_d = report["ablation_no_lidar_vs_legacy_switch"]
        for cname, st in ab.items():
            d = ab_d.get(cname)
            d_str = "基线" if cname == "legacy_switch_gate_race" else (
                format_difference(d)
            )
            lines.append(
                f"| `{cname}` | {st['valid']} | {st['wins']} / {st['losses']} / {st['ties']} | "
                f"**{st['points_rate']*100:.1f}%** | {st['worst_opponent_rate']*100:.1f}% | {d_str} |"
            )

    if "lidar_on_minus_off" in report:
        lines += ["", "### 同棋阵雷达开减关", "",
                  "| 策略 | 共同有效局 | 积分率差及 95% 区间（百分点） |", "|---|---:|---|"]
        for name, delta in report["lidar_on_minus_off"].items():
            lines.append(f"| {name} | {delta['common_games']} | {format_difference(delta)} |")

    if "golden_shootout" in report:
        lines += [
            "",
            "## 3. 60 秒金球加赛专精对决（对阵历史冠军 `legacy_switch_gate_race`）",
            "",
            "| 策略路线 | 有效局 | 胜 / 负 / 平 | 金球积分率 | 胜局中位进球耗时（秒） |",
            "|---|---:|---|---:|---:|",
        ]
        for cname, g in report["golden_shootout"].items():
            mt = f"{g['median_win_time_s']:.2f} s" if g["median_win_time_s"] is not None else "-"
            lines.append(f"| `{cname}` | {g['valid']} | {g['wins']} / {g['losses']} / {g['ties']} | **{g['points_rate']*100:.1f}%** | {mt} |")

    if "dr_stress" in report:
        lines += [
            "",
            "## 4. Sim-to-Real 强域随机化鲁棒盲测（麦轮横移折减 0.75–1.0、摩擦±25%、视觉漏检 5–18%、延迟 0–1 拍）",
            "",
            "| 策略路线 | 有效局 | 胜 / 负 / 待称重 | 扰动积分率 | 最难对手积分率 | 较旧冠军差值（百分点） |",
            "|---|---:|---|---:|---:|---|",
        ]
        dr = report["dr_stress"]
        dr_d = report["dr_stress_vs_legacy_switch"]
        for cname, st in dr.items():
            d = dr_d.get(cname)
            d_str = "基线" if cname == "legacy_switch_gate_race" else (
                format_difference(d)
            )
            lines.append(
                f"| `{cname}` | {st['valid']} | {st['wins']} / {st['losses']} / {st['ties']} | "
                f"**{st['points_rate']*100:.1f}%** | {st['worst_opponent_rate']*100:.1f}% | {d_str} |"
            )

    if "direct_duels" in report:
        lines += [
            "",
            "## 5. 冠军路线直接正面交锋（配对换边）",
            "",
            "| 对阵 | 有效局 | 左侧胜 / 右侧胜 / 平 | 左侧积分率 | 配对积分率差（百分点, 95% CI） |",
            "|---|---:|---|---:|---|",
        ]
        for match_name, d in report["direct_duels"].items():
            ci = d["diff_pp_and_ci95"]
            lines.append(
                f"| `{match_name}` | {d['valid']} | {d['left_wins']} / {d['right_wins']} / {d['ties']} | "
                f"**{d['left_points_rate']*100:.1f}%** | {format_difference(ci)} |"
            )

    if "cpu_latency" in report:
        lines += [
            "",
            "## 6. 零 CUDA 便携上车端 CPU 推理延迟实测（单线程 ONNX Runtime + NumPy）",
            "",
            "| 导出模型 | 测试帧数 | 中位耗时 P50 | P95 耗时 | P99 耗时 |",
            "|---|---:|---:|---:|---:|",
        ]
        for cname, lat in report["cpu_latency"].items():
            lines.append(f"| `{cname}` | {lat['iters']} | **{lat['p50_ms']:.3f} ms** | {lat['p95_ms']:.3f} ms | {lat['p99_ms']:.3f} ms |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("strategy_v2/results/review_benchmark"))
    p.add_argument("--ppo-ckpt", type=Path, default=Path("strategy_v2/results/ppo_generalist/policy_best.pt"))
    p.add_argument("--bpr-bundle", type=Path, default=Path("strategy_v2/results/psro_league/bpr_bundle.json"))
    p.add_argument("--layouts", type=int, default=12)
    p.add_argument("--seed", type=int, default=7000000)
    p.add_argument("--nworld", type=int, default=48)
    p.add_argument("--cpu-latency", action="store_true", help="Opt in to the separate board-side timing test")
    a = p.parse_args()
    if a.layouts < 1 or a.nworld < 1:
        p.error("--layouts and --nworld must be positive")
    if not a.ppo_ckpt.is_file() or not a.bpr_bundle.is_file():
        p.error("Five-way evaluation requires both --ppo-ckpt and --bpr-bundle")
    if any((a.out / name).exists() for name in ("benchmark_v2.json", "策略V2对比报告.md")):
        p.error("Choose a new --out directory to preserve existing results")

    t0 = monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    candidates = {
        "legacy_switch_gate_race": "legacy_switch_gate_race",
        "legacy_raid": "legacy_raid",
        "v2_hysteresis": "v2_hysteresis",
    }
    if a.ppo_ckpt.is_file():
        candidates["ppo_generalist"] = f"nn:{a.ppo_ckpt.resolve()}"
    if a.bpr_bundle.is_file():
        candidates["psro_bpr_meta"] = f"bpr:{a.bpr_bundle.resolve()}"
        bdata = json.loads(a.bpr_bundle.read_text(encoding="utf8"))
        rob_idx = int(bdata.get("robust_member_idx", 0))
        rob_entry = bdata["portfolio_entries"][rob_idx]
        if rob_entry["kind"] == "nn":
            candidates[f"psro_robust({rob_entry['name']})"] = f"nn:{resolve_member_path(a.bpr_bundle, rob_entry, 'path')}"
        # Also include the highest Nash-weight neural member if distinct from robust_member
        nn_entries = [e for e in bdata["portfolio_entries"] if e["kind"] == "nn"]
        if nn_entries:
            top_nash = max(nn_entries, key=lambda e: (e.get("nash_weight", 0.0), e.get("nash_score", 0.0)))
            if top_nash["name"] != rob_entry["name"] and top_nash["name"] != "ppo_generalist":
                candidates[f"psro_nash({top_nash['name']})"] = f"nn:{resolve_member_path(a.bpr_bundle, top_nash, 'path')}"

    runner = MatchRunner(nworld=a.nworld, lidar_opponent=True, shared_localization=True)

    print("=== [1/5] Canonical Blind League (lidar_opponent=True) ===", flush=True)
    can_res, can_grids = {}, {}
    for cname, cspec in candidates.items():
        st, grid = eval_candidate_vs_pool(
            runner, cspec, BLIND_OPPONENTS, layouts=a.layouts, seed_base=a.seed, lidar_opponent=True
        )
        can_res[cname] = st
        can_grids[cname] = grid
        print(f"  {cname:30s} pr={st['points_rate']*100:5.1f}% worst={st['worst_opponent_rate']*100:5.1f}% fouls/g={st['fouls_per_game']:.3f}", flush=True)
    can_diffs = {
        cname: layout_bootstrap_diff(can_grids[cname], can_grids["legacy_switch_gate_race"])
        for cname in candidates if cname != "legacy_switch_gate_race"
    }

    print("=== [2/5] No-LiDAR Camera-Only Ablation (lidar_opponent=False) ===", flush=True)
    ab_res, ab_grids = {}, {}
    for cname, cspec in candidates.items():
        st, grid = eval_candidate_vs_pool(
            runner, cspec, BLIND_OPPONENTS, layouts=a.layouts, seed_base=a.seed, lidar_opponent=False
        )
        ab_res[cname] = st
        ab_grids[cname] = grid
        print(f"  {cname:30s} pr={st['points_rate']*100:5.1f}% worst={st['worst_opponent_rate']*100:5.1f}%", flush=True)
    ab_diffs = {
        cname: layout_bootstrap_diff(ab_grids[cname], ab_grids["legacy_switch_gate_race"])
        for cname in candidates if cname != "legacy_switch_gate_race"
    }

    print("=== [3/5] Dedicated 60s Golden Goal Shootout ===", flush=True)
    gold_res = eval_golden_shootout(
        runner, candidates, "legacy_switch_gate_race", layouts=max(16, a.layouts * 2), seed_base=a.seed + 40000, lidar_opponent=True
    )
    for cname, g in gold_res.items():
        print(f"  {cname:30s} gold_pr={g['points_rate']*100:5.1f}% median_t={g['median_win_time_s']}", flush=True)

    print("=== [4/5] Sim-to-Real Domain Randomization Stress Benchmark ===", flush=True)
    dr_cfg = DomainRandomizationConfig()
    dr_res, dr_grids = {}, {}
    for cname, cspec in candidates.items():
        st, grid = eval_candidate_vs_pool(
            runner, cspec, BLIND_OPPONENTS, layouts=max(8, a.layouts // 2), seed_base=a.seed + 60000,
            lidar_opponent=True, dr_config=dr_cfg, dr_seed=9090,
        )
        dr_res[cname] = st
        dr_grids[cname] = grid
        print(f"  {cname:30s} dr_pr={st['points_rate']*100:5.1f}% worst={st['worst_opponent_rate']*100:5.1f}%", flush=True)
    dr_diffs = {
        cname: layout_bootstrap_diff(dr_grids[cname], dr_grids["legacy_switch_gate_race"])
        for cname in candidates if cname != "legacy_switch_gate_race"
    }

    print("=== [5/5] Direct Champions Duels ===", flush=True)
    duel_cands = {
        k: v for k, v in candidates.items()
        if k in ("legacy_switch_gate_race", "v2_hysteresis", "ppo_generalist", "psro_bpr_meta")
        or k.startswith("psro_nash(")
    }
    duels = eval_direct_duels(runner, duel_cands, layouts=max(12, a.layouts), seed_base=a.seed + 80000, lidar_opponent=True)

    if a.cpu_latency:
        from strategy_v2.portable_runtime import benchmark_cpu
        sample_pkt = Path("vision_net/sample_plan_input.json")
        cpu_lat = {"v2_hysteresis": benchmark_cpu("v2_hysteresis", sample_pkt, iters=300)}
        ppo_onnx = a.ppo_ckpt.with_suffix(".onnx")
        if ppo_onnx.is_file():
            cpu_lat["ppo_generalist.onnx"] = benchmark_cpu(str(ppo_onnx), sample_pkt, iters=300)
        if a.bpr_bundle.is_file():
            cpu_lat["psro_bpr_bundle"] = benchmark_cpu(str(a.bpr_bundle), sample_pkt, iters=300)

    report = {
        "seed_base": a.seed,
        "layouts": a.layouts,
        "opponents": list(BLIND_OPPONENTS),
        "wall_seconds": round(monotonic() - t0, 2),
        "canonical_lidar": can_res,
        "canonical_lidar_vs_legacy_switch": can_diffs,
        "ablation_no_lidar": ab_res,
        "ablation_no_lidar_vs_legacy_switch": ab_diffs,
        "golden_shootout": gold_res,
        "dr_stress": dr_res,
        "dr_stress_vs_legacy_switch": dr_diffs,
        "direct_duels": duels,
        "shared_localization": True,
        "lidar_on_minus_off": {
            name: layout_bootstrap_diff(can_grids[name], ab_grids[name]) for name in candidates
        },
    }
    if a.cpu_latency:
        report["cpu_latency"] = cpu_lat
    (a.out / "benchmark_v2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    write_markdown_report(a.out / "策略V2对比报告.md", report)
    print(f"Benchmark report written to {a.out / '策略V2对比报告.md'}", flush=True)


if __name__ == "__main__":
    main()
