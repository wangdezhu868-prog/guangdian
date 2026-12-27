"""Matched, layout-clustered GPU summaries for held-out guard comparisons."""
import argparse
import csv
import json
from pathlib import Path

import torch

from strategy_v2.exit_stats import _grid, _read, _complete
from strategy_v2.paired_review import ROOT, save


def _pooled(groups):
    """Resample boards within each domain, preserve all its opponents and colors."""
    rng = torch.Generator(device="cuda").manual_seed(2026)
    draws = torch.zeros((8192, 2), device="cuda", dtype=torch.float64)
    totals = torch.zeros(2, device="cuda", dtype=torch.float64)
    better = worse = 0
    for a, b, layouts in groups:
        keep = _complete(a, b)
        d = torch.where(keep, a-b, 0.)
        sums = _grid(d, layouts).sum(1)
        ns = _grid(keep, layouts).sum(1)
        rows = torch.stack((sums, ns), 1)
        idx = torch.randint(layouts, (len(draws), layouts), device="cuda", generator=rng)
        draws += rows[idx].sum(1)
        totals += rows.sum(0)
        better += int((d>0).sum())
        worse += int((d<0).sum())
    bound = torch.quantile(100*draws[:,0]/draws[:,1], draws.new_tensor([.025, .975]))
    return dict(n=int(totals[1]), gain=float(totals[0]), better=better, worse=worse,
                pp=round(float(100*totals[0]/totals[1]), 2), ci=[round(s,2) for s in bound.tolist()])


def _csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(root):
    primary = json.loads((root/"selection.json").read_text("utf8"))["gate"]
    pairs, rows, cases, trials = {}, [], [], {}
    for name in ("test", "test_dr", "transfer"):
        folder = root / name
        m, d, decisions, i = _read(folder)
        summary = json.loads((folder/"summary.json").read_text("utf8"))
        trials[name] = {}
        for arm, row in decisions.items():
            s = summary["arms"][arm]
            pair = summary["paired_vs_baseline"].get(arm)
            pairs.setdefault(arm, []).append((d["points"][row, i], d["points"][0], m["layouts"]))
            rows.append(dict(split=name, policy=arm, valid=s["valid"], wins=s["wins"], losses=s["losses"],
                        pending=s["ties"], points_pct=s["pct"], regulation_ties=s["reg_ties"], exits=s["exits"],
                        reached=s["exit"]["reached"], clear_started=s["exit"]["cleared"],
                        contact_games=s["contact_games"], paired_games=pair["games"] if pair else "",
                        paired_gain=pair["net_points"] if pair else "", diff_pp=pair["diff_pp"] if pair else "",
                        lower=pair["ci95"][0] if pair else "", upper=pair["ci95"][1] if pair else ""))
            if pair:
                trials[name][arm] = pair["net_points"]
        row = decisions[primary]
        for j in torch.where(row>0)[0].tolist():
            r = int(row[j])
            x = d["features"][r-1, j]
            cases.append(dict(split=name, seed=m["first_seed"] + j//2 % m["layouts"],
                         opponent=m["opponents"][j//(2*m["layouts"])], side=("red","white")[j%2],
                         seconds=m["times"][r-1], entry_ev=round(float(20*x[1]),4),
                         own_ev=round(float(20*x[2]),4), rival_home=int(x[6]), rival_away=int(x[7]),
                         before_own=int(d["before"][r-1,j,0]), before_rival=int(d["before"][r-1,j,1]),
                         static_own=int(d["score"][0,j,0]), static_rival=int(d["score"][0,j,1]),
                         exit_own=int(d["score"][r,j,0]), exit_rival=int(d["score"][r,j,1]),
                         reached=int(d["reached"][r,j]), clear_started=int(d["cleared"][r,j]),
                         static_points=float(d["points"][0,j]), exit_points=float(d["points"][r,j])))
    _csv(root/"comparisons.csv", rows)
    if cases:
        _csv(root/"departures.csv", cases)
    result = dict(gate=primary, pooled={arm:_pooled(g) for arm,g in pairs.items()}, by_domain=trials)
    for key, dirs in (("tree_audit", ["audit", "audit_dr"]),
                      ("trail_audit", ["trail/standard", "trail/perturbed"])):
        groups = {}
        for name in dirs:
            folder = root/name
            if not (folder/"raw.json").exists():
                break
            m = json.loads((folder/"manifest.json").read_text("utf8"))
            raw = json.loads((folder/"raw.json").read_text("utf8"))
            def points(arm):
                p = torch.tensor(raw[arm]["points"], device="cuda")
                return p.masked_fill(p<0, torch.nan)
            for arm in ("online", "lane", "replay"):
                groups.setdefault(arm, []).append((points(arm), points("static"), m["layouts"]))
            groups.setdefault("lane_vs_online", []).append((points("lane"), points("online"), m["layouts"]))
        else:
            result[key] = {k:_pooled(g) for k,g in groups.items()}
    save(root/"pooled.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "by_domain"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"results"/"dynamic_guard")
    export(p.parse_args().root)
