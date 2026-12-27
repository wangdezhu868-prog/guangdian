"""CPU-only, paired analysis of feint_fork. No arena or policy imports."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / "results" / "feint"
ARMS = ("bank", "direct", "read", "repeat")
GROUPS = (("draw", 1, "away"), ("recall", 3, "returned"))


def _mean(x, scale=1.):
    return round(float(x.mean()) * scale, 4) if x.size else None


def _arm(a, event):
    p = a["points"]
    return dict(
        moved=int(a[event].sum()), moved_pct=_mean(a[event], 100),
        own_delta=_mean(a["own_delta"]), rival_delta=_mean(a["rival_delta"]),
        net_9s45=_mean(a["net"]), net_sum=float(a["net"].sum()),
        wins=int((p == 1).sum()), draws=int((p == .5).sum()), losses=int((p == 0).sum()),
        win_pct=_mean(p == 1, 100), points_pct=_mean(p, 100),
    )


def _compare(a, b, event):
    """Paired differences, including spontaneous movement in controls."""
    move = a[event].astype(int) - b[event].astype(int)
    delta = a["points"] - b["points"]
    return dict(
        both_moved=int((a[event] & b[event]).sum()),
        first_only=int((move > 0).sum()), second_only=int((move < 0).sum()),
        movement_pp=_mean(move, 100),
        net_9s45_diff=_mean(a["net"] - b["net"]),
        changed_9s45=int(((a["own_delta"] != b["own_delta"]) |
                          (a["rival_delta"] != b["rival_delta"])).sum()),
        changed_final_score=int((a["score"] != b["score"]).any(axis=1).sum()),
        improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
        changed_outcome=int((delta != 0).sum()),
        points_diff=float(delta.sum()), points_pp=_mean(delta, 100),
    )


def summarize(folder):
    folder = Path(folder)
    meta, raw = [json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                 for name in ("manifest", "fork")]
    rivals = [b for _, b in meta["pairs"]]
    layouts = meta["layouts"]
    n = 2 * layouts * len(rivals)
    if not n or len(set(rivals)) != len(rivals) or set(raw["arms"]) != set(ARMS):
        raise ValueError("Invalid fork protocol or duplicate opponents")
    row = np.arange(n)
    layout = (row // 2) % layouts
    role = row // (2 * layouts)
    arms = {}
    for name in ARMS:
        a = {}
        for k in ("points", "stage0", "restart", "away", "returned", "own_delta", "rival_delta", "score"):
            x = np.asarray(raw["arms"][name][k], dtype=float)
            if x.shape != ((n, 2) if k == "score" else (n,)) or not np.isfinite(x).all():
                raise ValueError(f"Bad shape or non-finite values in {name}.{k}")
            if k in ("restart", "away", "returned"):
                if not np.isin(x, [0, 1]).all():
                    raise ValueError(f"Bad event {name}.{k}")
                x = x.astype(bool)
            a[k] = x
        if not np.isin(a["points"], [-1., 0., .5, 1.]).all():
            raise ValueError(f"Invalid match outcome in {name}")
        a["net"] = a["own_delta"] - a["rival_delta"]
        arms[name] = a

    valid = np.logical_and.reduce([a["points"] >= 0 for a in arms.values()])
    restart = np.logical_or.reduce([a["restart"] for a in arms.values()])
    clean = valid & ~restart

    def panel(selected, event, keep_restart=False):
        mask = selected & (valid if keep_restart else clean)
        sub = {name: {k: v[mask] for k, v in a.items()} for name, a in arms.items()}
        return dict(
            eligible=int(selected.sum()), invalid=int((selected & ~valid).sum()),
            restarted_valid=int((selected & valid & restart).sum()),
            n=int(mask.sum()), unique_layouts=len(np.unique(layout[mask])),
            arms={name: _arm(a, event) for name, a in sub.items()},
            read_vs_bank=_compare(sub["read"], sub["bank"], event),
            read_vs_direct=_compare(sub["read"], sub["direct"], event),
            repeat_vs_bank=_compare(sub["repeat"], sub["bank"], event),
        )

    groups = {}
    x,y=np.asarray(raw["initial"],dtype=float).T
    for key, stage, event in GROUPS:
        selected = arms["read"]["stage0"] == stage
        at_door=((x>2520)&(np.abs(y)<=260)) if stage==1 else ((x<920)&(np.abs(y)<540))
        groups[key] = dict(
            stage0=stage, event=event, overall=panel(selected, event),
            near_goal_only=panel(selected & at_door,event),
            by_opponent={r: panel(selected & (role == j), event) for j, r in enumerate(rivals)},
            sensitivity_including_restarts=panel(selected, event, keep_restart=True),
        )
    base, replay = arms["bank"], arms["repeat"]
    replay_diff = _compare(
        {k: v[clean] for k, v in replay.items()},
        {k: v[clean] for k, v in base.items()}, "away")
    replay_diff.update(
        event="away", n=int(clean.sum()),
        changed_returned=int(((base["returned"] != replay["returned"]) & clean).sum()),
        changed_validity_all=int(((base["points"] < 0) != (replay["points"] < 0)).sum()),
        changed_restart_all=int((base["restart"] != replay["restart"]).sum()),
    )
    return dict(
        base_states=n, layouts=layouts, common_valid=int(valid.sum()), clean=int(clean.sum()),
        groups=groups, repeat_vs_bank_all=replay_diff,
        notes=[
            "按 read 首步分组，同一局面的四支共用筛选条件，不按事后是否响应或胜负筛选。",
            "四支任一无效即排除。主表另排除任一支在位移观察期内记录了重开的局面。敏感性表保留有效重开局面。",
            "位移按裁判轨迹判定，观察分叉后 0.15 至 5.25 秒间连续两帧。离门或回防信号也可能自然发生，不能视作主观上受骗。",
            "net_9s45 为分叉后 9.45 秒我方分数增量减对方增量的均值，可能包含位移观察期之后的重开。",
            "points_pct 为常规局胜计一分、平计半分的平均得分率，win_pct 为纯胜率。差值按前者减后者，pp 为百分点。",
            "n 是共同起点数量，repeat 是原打法重复执行，仅检查漂移。同一布局跨阵营和对手复用。独立布局数有限，分组结果仅作描述，空组均值记为 null。",
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Run folder under strategy_v2/results/feint")
    root = ROOT / parser.parse_args().name
    report = summarize(root)
    dest = root / "summary.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for key, group in report["groups"].items():
        a = group["overall"]
        print(key, a["n"], "/", a["eligible"], "layouts", a["unique_layouts"])
        for name in ARMS:
            v = a["arms"][name]
            print(" ", name, "moved", v["moved"], "net", v["net_9s45"],
                  "W/D/L", v["wins"], v["draws"], v["losses"], "points %", v["points_pct"])
    print(dest)
