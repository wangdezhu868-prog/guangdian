"""CPU-only replay of the frozen 102 s prior on unseen board groups."""
import json
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from strategy_v2 import reply294_draw as dd


def calibration(y, p):
    bins = np.minimum((p * 20).astype(int), 19)
    tab = []
    for b in np.unique(bins):
        m = bins == b
        tab.append(dict(low=int(b)/20, high=int(b+1)/20, n=int(m.sum()),
                        predicted=float(p[m].mean()), observed=float(y[m].mean())))
    ece = sum(t["n"]*abs(t["observed"]-t["predicted"]) for t in tab) / len(y)
    return dict(mean=float(p.mean()), brier=float(brier_score_loss(y, p)),
                auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
                ece=ece, bins=tab)


def delta(data, other):
    """Sample full boards within each domain, preserving opponents and sides."""
    y = data["y"]
    diff = (data["p"]-y)**2 - (data[other]-y)**2
    rng = np.random.default_rng(dd.SEED)
    num = np.zeros(16384)
    den = np.zeros_like(num)
    for domain in np.unique(data["domain"]):
        mask = data["domain"] == domain
        boards, ids = np.unique(data["board"][mask], return_inverse=True)
        count = np.bincount(ids)
        totals = np.bincount(ids, weights=diff[mask])
        for i in range(0, len(num), 512):
            idx = rng.integers(len(boards), size=(512, len(boards)))
            num[i:i+512] += totals[idx].sum(1)
            den[i:i+512] += count[idx].sum(1)
    return dict(diff=float(diff.mean()), ci95=np.percentile(num/den, [2.5, 97.5]).tolist())


def metrics(data, bootstrap=True):
    y = data["y"]
    stats = dict(n=len(y), boards=len(np.unique(data["board"])), observed=float(y.mean()))
    for k in ("p0", "side_only", "p"):
        stats[k] = calibration(y, data[k])
        if k != "p" and bootstrap:
            stats["brier_minus_"+k] = delta(data, k)
    return stats


def check(tag, index):
    keys, tape, m = dd.ordered("reply294", tag)
    path = dd.OUT / (tag+".npz")
    with np.load(path) as pred, np.load(dd.OUT/"model.npz") as model:
        for k in keys:
            np.testing.assert_array_equal(keys[k], pred[k])
        p, p0 = pred["p"], pred["p0"]
        np.testing.assert_array_equal(p, dd.predict(tape, keys["side"]))
        np.testing.assert_array_equal(p0, np.full_like(p, model["p0"]))
        side_only = dd._logistic(keys["side"][:, None], model["side_weight"], model["side_bias"])
        t = np.zeros_like(tape)
        t[:, :, 2:7] = tape[:, :, 2:7]
        np.testing.assert_array_equal(p, dd.predict(t, keys["side"]))
    valid, y, unresolved = dd.labels("reply294", tag, m)
    n = len(y)
    # Outcome information is used only after prediction for a tie subgroup.
    folder = dd.BASE / "reply294" / tag
    with np.load(folder/"outcomes.npz") as out, np.load(folder/"choices.npz") as choices:
        for k in keys:
            np.testing.assert_array_equal(keys[k], out[k])
        np.testing.assert_array_equal(out["gold_ok"][:n], valid)
        np.testing.assert_array_equal(out["gold"][:n] == keys["side"][:n], y)
        idx = (np.arange(n), choices["reply"][:n])
        tie = out["valid"][idx].astype(bool) & out["draw"][idx].astype(bool)
    data = dict(board=keys["board"][:n], domain=np.full(n, index), y=y, p=p[:n],
                p0=p0[:n], side_only=side_only[:n], tie=tie)
    return {k: v[valid] for k, v in data.items()}, dict(
        predictions=dd.digest(path), gold=dd.digest(dd.BASE/"reply294"/(tag+"_gold.json")),
        n_recomputed=len(p), excluded_internal=len(p)-n, unresolved=unresolved, invalid=int((~valid).sum()))


def brief(r):
    d = r["pooled"]["brier_minus_p0"]
    l, u = d["ci95"]
    decision = ("新棋阵上，模型的 Brier 分数低于常数基线。" if u < 0 else
                "新棋阵上，模型的 Brier 分数高于常数基线。" if l > 0 else
                "新棋阵没有给出模型优于常数基线的可靠证据。")
    lines = [
        "# 常规局第 102 秒能否预测金球胜率",
        "",
        f"{decision} 配对 Brier 差为 {d['diff']:+.6f}，按固定场地与扰动场地分别整棋阵重采样 16384 次，95% 区间为 [{l:+.6f}, {u:+.6f}]。负值有利于模型。",
        "",
        "旧数据含 reserve、confirm294、whole294 的六个场次，576 个棋阵共 9216 条有效金球标签。"
        "每个棋阵的八类对手和红白双方保持在同一折。没有金球的 reserve/fit 未参与训练。"
        "新数据固定为 reply294 的 fixed、noise 两组，参数及主指标在读取两组金球标签前冻结。",
        "",
        "使用 [scikit-learn L2 逻辑回归](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)"
        "和 [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)。"
        "输入仅含本方颜色以及 0 至 18 秒、18.6 至 102 秒两个时窗内对手位置、速度、轨迹新鲜率和两端门区附近的停留比例。"
        "对手编号、棋阵编号、计分真值、后续动作、金球状态均不进入模型。",
        "",
        "| 样本 | 预测方式 | 棋阵 | 对局 | 实际胜率 | 预测均值 | Brier ↓ | AUC ↑ | ECE ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in (("old_oof","旧集六折"),("fixed","固定"),("noise","扰动"),
                      ("pooled","新集合计"),("tied","新集实际平局")):
        s = r[key]
        for k, label in (("p0", "常数"), ("side_only", "仅本方颜色"), ("p", "含对手轨迹")):
            a = s[k]
            auc = "—" if a["auc"] is None else f"{a['auc']:.4f}"
            lines.append(f"| {name} | {label} | {s['boards']} | {s['n']} | {s['observed']:.2%} | "
                         f"{a['mean']:.2%} | {a['brier']:.6f} | {auc} | {a['ece']:.4f} |")
    lines += [
        "",
        "常数采用旧数据胜率，旧集六折各用其训练折均值。ECE 采用固定 5 个百分点宽的等宽箱，校准表见 report.json。"
        "新集实际平局仅事后取冻结 reply 路径常规局平分且有效的子集。"
        "金球使用重排棋阵和既定 PPO 策略，未决计未胜。四类内部对手无金球标签，已保留预测但不纳入验证。",
        "",
        "该值估计进入金球后的获胜概率。选择拖平仍需比较各操作导致常规胜、平、负的概率。"
        "同一棋阵的金球结果相关，不能把分支复制成多个独立样本，也不能用本次验证修改预测器后仍称独立验证。",
        "",
        "## 离线重放",
        "",
        "从项目根目录运行以下命令。第三条会重新核对每局键顺序、模型哈希、未用通道清零前后的一致性、逐局预测和金球标签。",
        "",
        "    D:/Anaconda/python.exe -m strategy_v2.reply294_draw fit",
        "    D:/Anaconda/python.exe -m strategy_v2.reply294_draw export",
        "    D:/Anaconda/python.exe -m strategy_v2.reply294_draw_check",
        "",
        "部署端用 reply294_draw.predict(tape, side) 读取 model.npz 的 17 维权重与截距。"
        "每域预测文件保留 2304 行，board、role、side 对应原始 data.npz 的同一行，p 为模型胜率，p0 为常数胜率。",
    ]
    return "\n".join(lines) + "\n"


def main():
    lock = json.loads((dd.OUT/"lock.json").read_text("utf8"))
    assert lock["implementation"] == dd.digest(dd.__file__)
    assert lock["model"] == dd.digest(dd.OUT/"model.npz")
    with np.load(dd.OUT/"oof.npz") as a:
        old = dict(a)
    for b in np.unique(old["board"]):
        assert len(np.unique(old["fold"][old["board"] == b])) == 1
    r = dict(audit={}, old_oof=metrics(old, False), lock=dd.digest(dd.OUT/"lock.json"),
             check=dd.digest(__file__))
    rows = []
    seen = set(old["board"])
    for i, tag in enumerate(dd.NEW):
        data, r["audit"][tag] = check(tag, i)
        assert not seen.intersection(data["board"])
        seen.update(data["board"])
        rows.append(data)
        r[tag] = metrics(data)
    all_rows = {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}
    r["pooled"] = metrics(all_rows)
    r["tied"] = metrics({k: v[all_rows["tie"]] for k, v in all_rows.items()})
    dd.save("report.json", r)
    (dd.OUT/"金球胜率验算.md").write_text(brief(r), "utf8")
    print("Pooled Brier vs constant", r["pooled"]["brier_minus_p0"])
    print("Pooled Brier vs side", r["pooled"]["brier_minus_side_only"])
    print("Tied Brier vs constant", r["tied"]["brier_minus_p0"])


if __name__ == "__main__":
    main()
