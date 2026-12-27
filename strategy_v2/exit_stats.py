"""CUDA analysis of matched guard/exit trials. No simulation is run here.

Compare policies on *all* valid paired games. A decision to leave is itself
an outcome of the policy. Comparisons restricted to exits are descriptive.
"""
import argparse
import json
from pathlib import Path

import torch

from strategy_v2.paired_review import layout_bootstrap_diff, save


def _count(points):
    """Report wins and points separately. An unresolved gold earns half a point."""
    valid = int(points.isfinite().sum())
    wins, losses, pending = [int((points == p).sum()) for p in (1., 0., .5)]
    return dict(valid=valid, wins=wins, losses=losses, ties=pending,
                win_pct=round(100 * wins / valid, 2) if valid else None,
                pct=round(100 * (wins + pending * .5) / valid, 2) if valid else None)


def _grid(values, layouts):
    """Opponent, layout, color -> layout, adjacent red/white for each opponent."""
    return values.reshape(-1, layouts, 2).transpose(0, 1).flatten(1)


def _complete(a, b):
    """Discard both colors if one is invalid for either policy."""
    good = a.isfinite() & b.isfinite()
    return good.reshape(-1, 2).all(1).repeat_interleave(2)


def _changes(a, b, mask):
    """Policy minus baseline on the specified games, including half-point moves."""
    delta = (a - b)[mask & a.isfinite() & b.isfinite()]
    improved, worse = int((delta > 0).sum()), int((delta < 0).sum())
    return dict(games=delta.numel(), improved=improved, worse=worse,
                unchanged=delta.numel() - improved - worse, net_points=float(delta.sum()))


def _paired(a, b, layouts):
    mask = _complete(a, b)
    result = layout_bootstrap_diff(_grid(a, layouts), _grid(b, layouts))
    result.update(_changes(a, b, mask))
    return result


def _read(folder):
    meta, raw, decisions = [json.loads((folder / f"{k}.json").read_text("utf8"))
                            for k in ("manifest", "outcomes", "decisions")]
    opponents, times, names = meta["opponents"], meta["times"], meta["features"]
    layouts = meta["layouts"]
    if (layouts <= 0 or not opponents or len(set(opponents)) != len(opponents)
            or not times or times != sorted(set(times)) or len(set(names)) != len(names)):
        raise ValueError("Invalid layouts, opponents, times or feature names")
    t, n = len(times), 2 * layouts * len(opponents)
    shapes = dict(features=(t, n, len(names)), eligible=(t, n), before=(t, n, 2),
                  points=(t + 1, n), score=(t + 1, n, 2), risk=(t + 1, n, 3),
                  reached=(t + 1, n), cleared=(t + 1, n))
    data = {}
    for key, shape in shapes.items():
        value = torch.tensor(raw[key], device="cuda")
        if value.shape != shape or not value.isfinite().all():
            raise ValueError(f"Expected finite {key} with shape {shape}")
        data[key] = value
    for key in ("eligible", "reached", "cleared"):
        if not ((data[key] == 0) | (data[key] == 1)).all():
            raise ValueError(f"Expected binary {key}")
    p = data["points"].float()
    if not ((p == -1) | (p == 0) | (p == .5) | (p == 1)).all():
        raise ValueError("Points must be -1, 0, 0.5 or 1")
    data["points"] = p.masked_fill(p < 0, torch.nan)
    own, rival = data["score"].unbind(-1)
    data["reg"] = (.5 + .5 * torch.sign(own - rival)).masked_fill(p < 0, torch.nan)
    if ((p >= 0) & (own != rival) & (p != data["reg"])).any():
        raise ValueError("Final points disagree with a decisive regulation score")
    if "static" not in decisions:
        raise ValueError("Missing static baseline")
    index = torch.arange(n, device="cuda")
    for name, values in decisions.items():
        row = torch.tensor(values, device="cuda")
        if (row.shape != (n,) or row.dtype != torch.long or (row < 0).any()
                or (row > t).any() or (name == "static" and row.any())):
            raise ValueError(f"Invalid decision indices for {name}")
        if ((row > 0) & ~data["eligible"][(row - 1).clamp_min(0), index].bool()).any():
            raise ValueError(f"Ineligible exit in {name}")
        decisions[name] = row
    return meta, data, decisions, index


def _exit(mask, d, baseline):
    """Describe selected games. Before/after uses regulation scores, not gold."""
    valid = mask & d["points"].isfinite()
    common = valid & baseline["points"].isfinite()
    before, after = d["before"][valid], d["score"][valid]
    result = _count(d["points"][mask])
    result.update(
        exits=int(mask.sum()), reached=int(d["reached"][valid].sum()),
        cleared=int(d["cleared"][valid].sum()), contact_games=int(d["contact"][valid].sum()),
        before_sum=before.sum(0).tolist(), after_sum=after.sum(0).tolist(),
        own_down=int((before[:, 0] > after[:, 0]).sum()),
        rival_down=int((before[:, 1] > after[:, 1]).sum()),
        lost_home=int(((before[:, 0] > 0) & (after[:, 0] <= 0)).sum()),
        rival_zero_before=int((before[:, 1] == 0).sum()),
    )
    # The opponent can lose pieces even when we stay. Use the matched terminal
    # scores to estimate what was gained or sacrificed specifically by leaving.
    delta = d["score"][common] - baseline["score"][common]
    vs = _changes(d["points"], baseline["points"], common)
    vs.update(score_delta_sum=delta.sum(0).tolist(),
              own_down=int((delta[:, 0] < 0).sum()), rival_down=int((delta[:, 1] < 0).sum()),
              contact_games=int(d["contact"][common].sum()),
              static_contact_games=int(baseline["contact"][common].sum()))
    result["vs_static"] = vs
    return result


def _arm(d, baseline):
    p, reg = d["points"], d["reg"]
    valid, gold = p.isfinite(), reg == .5
    result = _count(p)
    result.update(
        scheduled=len(p), invalid=len(p) - result["valid"],
        reg_wins=int((reg == 1).sum()), reg_losses=int((reg == 0).sum()),
        reg_ties=int(gold.sum()), gold_games=int(gold.sum()),
        gold_wins=int((gold & (p == 1)).sum()), gold_losses=int((gold & (p == 0)).sum()),
        gold_pending=int((gold & (p == .5)).sum()),
        contact_games=int(d["contact"][valid].sum()), contact_counts=d["risk"][valid].sum(0).tolist(),
        exits=int((d["row"] > 0).sum()), exit=_exit(d["row"] > 0, d, baseline))
    return result


def _comparison(d, baseline, layouts):
    a, b = d["points"], baseline["points"]
    matched = _complete(a, b)
    result = _paired(a, b, layouts)
    result.update(
        regulation=_paired(d["reg"], baseline["reg"], layouts),
        invalid_disagreements=int((a.isfinite() != b.isfinite()).sum()),
        dropped_unpaired=int((a.isfinite() & b.isfinite() & ~matched).sum()),
        exits=int(((d["row"] > 0) & matched).sum()),
        contact_games=int(d["contact"][matched].sum()),
        static_contact_games=int(baseline["contact"][matched].sum()),
    )
    return result


def _diagnostics(raw):
    """Look for branch drift on controls and inconsistent shared gold outcomes."""
    p = raw["points"]
    inactive = ~raw["eligible"].bool()
    equal_points = (p[1:] == p[0]) | (~p[1:].isfinite() & ~p[0].isfinite())
    tied = raw["reg"] == .5
    # A game's gold draw is shared across any number of tied branches.
    low = p.masked_fill(~tied, torch.inf).amin(0)
    high = p.masked_fill(~tied, -torch.inf).amax(0)
    return dict(
        inconsistent_gold_games=int((low < high).sum()),
        ineligible_rows=int(inactive.sum()),
        ineligible_points_mismatch=int((inactive & ~equal_points).sum()),
        ineligible_score_mismatch=int((inactive & (raw["score"][1:] != raw["score"][0]).any(-1)).sum()),
        ineligible_contact_mismatch=int((inactive & (raw["risk"][1:] != raw["risk"][0]).any(-1)).sum()),
    )


@torch.no_grad()
def summarize(folder):
    """Reconstruct every policy from its first triggered branch per game."""
    meta, raw, decisions, index = _read(Path(folder))
    layouts, features = meta["layouts"], meta["features"]
    arms, paired = {}, {}

    def select(row):
        d = {k: raw[k][row, index] for k in ("points", "reg", "score", "risk", "reached", "cleared")}
        d["row"] = row
        d["contact"] = (d["risk"] > 0).any(-1)
        d["before"] = raw["before"][(row - 1).clamp_min(0), index]
        return d

    baseline = select(decisions["static"])
    for name, row in decisions.items():
        d = select(row)
        arm = arms[name] = _arm(d, baseline)
        arm["by_opponent"] = {}
        if name != "static":
            paired[name] = _comparison(d, baseline, layouts)
            paired[name]["by_opponent"] = {}
        for i, opponent in enumerate(meta["opponents"]):
            part = slice(2 * i * layouts, 2 * (i + 1) * layouts)
            a = {k: v[part] for k, v in d.items()}
            b = {k: v[part] for k, v in baseline.items()}
            arm["by_opponent"][opponent] = _arm(a, b)
            if name != "static":
                paired[name]["by_opponent"][opponent] = _comparison(a, b, layouts)
        arm["by_time"] = {str(t): _exit(row == j, d, baseline)
                          for j, t in enumerate(meta["times"], start=1)}
        own, rival = d["before"].unbind(-1)
        margins = dict(ahead=own > rival, tied=own == rival, behind=own < rival)
        arm["by_true_margin"] = {k: _exit((row > 0) & mask, d, baseline)
                                 for k, mask in margins.items()}
        if {"rival_home", "rival_away"}.issubset(features):
            x = raw["features"][(row - 1).clamp_min(0), index]
            home, away = [x[:, features.index(key)] > .5 for key in ("rival_home", "rival_away")]
            groups = dict(at_our_goal=home & ~away, at_rival_goal=away & ~home, other=home == away)
            arm["by_position"] = {k: _exit((row > 0) & mask, d, baseline)
                                  for k, mask in groups.items()}
    return dict(baseline="static", arms=arms, paired_vs_baseline=paired, diagnostics=_diagnostics(raw),
                trial={k: meta[k] for k in ("first_seed", "layouts", "opponents", "dr", "times")},
                notes=[
                    "win_pct counts wins. pct and paired differences award half a point for pending gold.",
                    "Regulation and contact counts use final-valid games. Contact flags exclude gold.",
                    "Paired differences require complete color pairs and resample entire layouts.",
                    "Exit counts include invalid games. Other exit metrics use valid exits. Scores are [own, rival].",
                    "Exit vs_static is descriptive on mutually valid exits, without the two-color requirement.",
                    "by_true_margin uses simulator truth at departure for retrospective analysis only.",
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = summarize(args.folder)
    save(args.folder / "summary.json", report)
    print("Branch diagnostics", report["diagnostics"])
    for name, stats in report["arms"].items():
        paired = report["paired_vs_baseline"].get(name, {})
        print(name, "reg W/L/T", stats["reg_wins"], stats["reg_losses"], stats["reg_ties"],
              "final W/L/P", stats["wins"], stats["losses"], stats["ties"],
              "points %", stats["pct"], "exits", stats["exits"], "delta pp", paired.get("diff_pp"),
              "95% CI", paired.get("ci95"))
