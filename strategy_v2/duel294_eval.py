"""CPU-only readback of actual deployment games with board-stratified paired inference."""
import numpy as np
from strategy_v2.duel294_trial import ARMS, OUT, SEAL, SETS, bound, metrics, seal
from strategy_v2.pulse_data import digest,read,save


def compare(rows,first,second,*,external=True,reg=False,pair=False):
    prefix = "reg_" if reg else ""
    subset = [first,second] if pair else list(range(4))
    parts = []
    new = cleared = 0
    for data in rows:
        ok = (data["external"]==external) & data[prefix+"valid"][:,subset].all(1)
        wins = data[prefix+"win"][ok]
        alerts = data[prefix+"alert"][ok]
        delta = wins[:,first].astype(int)-wins[:,second]
        parts.append((data["board"][ok],delta))
        new += int((alerts[:,first]&~alerts[:,second]).sum())
        cleared += int((~alerts[:,first]&alerts[:,second]).sum())
    all_values = np.concatenate([p[1] for p in parts])
    if not len(all_values):
        return dict(n=0)
    result = metrics.bootstrap(parts)
    result.update(n=len(all_values),plus=int((all_values>0).sum()),minus=int((all_values<0).sum()),
                  gain=float(all_values.mean()),new=new,cleared=cleared)
    return result


def table(rows,external=True,reg=False):
    data = metrics.table(rows,external,reg)
    if not data["n"]:
        return data
    data["contrast"]["dueling_minus_blind"] = compare(rows,1,2,external=external,reg=reg)
    for j in (1,2):
        check = compare(rows,j,0,external=external,reg=reg)
        check.pop("n")
        if data["contrast"][ARMS[j]]!=check:
            raise ValueError("contrasts disagree")
    return data


def evaluate(groups,proof):
    rows = list(groups.values())
    primary = table(rows)
    pairs = {ARMS[i]+"_minus_"+ARMS[j]:compare(rows,i,j,pair=True) for i,j in ((1,0),(1,2),(2,0))}
    test = primary["contrast"].get("dueling")
    result = dict(primary=primary,selfplay=table(rows,False,True),regulation=table(rows,True,True),
                  paired=pairs,proof=proof,promote=bool(test and test["ci975"][0]>0 and
                  test["new"]<=test["cleared"]),**{k:table([v]) for k,v in groups.items()})
    return result


def render(result):
    lines = ["# 294 mm 对手反应建模的整场检验", "",
        "两种网络使用相同的可见传感器历史和本车策略状态。完整模型联合预测对手反应，"
        "消融模型去掉反应监督和价值网络中的预测分布输入，仍能看到对手位置与速度。",
        "", "36、60、90 秒按各自实际观察重新决策。每次主动干预后七速度避碰持续 9.6 秒。"
        "所有方案的 102、105、111 秒都调用冻结的 whole294，根据各自真实父局重新判断。",
        "", "外部八对手的常规平局按同一 PPO 金棋对局判定，仍平计零胜。内部四对手仅计常规。"
        "警报包括撞击、顶压和僵持重置，外部整场计入实际进入的金棋。",
        "", "|范围|方案|胜 / 平 / 负|胜率|警报局|干预 0 / 1 / 2 / 3 次|",
        "|---|---|---:|---:|---:|---:|"]
    names = {"whole":"原打法","dueling":"完整模型","blind":"消融模型"}
    groups = (("primary","两域外部"),("fixed","固定外部"),("noise","扰动外部"),
              ("regulation","外部常规"),("selfplay","内部常规"))
    for g,label in groups:
        for k,row in result[g]["arms"].items():
            count = " / ".join(map(str,row["interventions"]))
            lines.append(f"|{label}|{names[k]}|{row['win']} / {row['tie']} / {row['loss']}|"
                         f"{row['rate']:.2%}|{row['alerts']}|{count}|")
    lines += ["","## 配对胜率差","",
        "主比较取两域外部对手、四支均有效的配对。按域分别整阵重采样 16384 次。"
        "沿用前轮双侧 97.5% 区间作为晋级门槛，完整模型对原打法须下界为正、警报局不增加且重放一致。"
        "完整模型对消融模型用于判断反应建模贡献。后者及其他分组均为次要分析。",
        "", "|范围|比较|组数|胜率差|97.5% 区间|多赢 / 少赢|新增 / 消除警报|",
        "|---|---|---:|---:|---:|---:|---:|"]
    contrasts = (("dueling","完整减原打法"),("dueling_minus_blind","完整减消融"),("blind","消融减原打法"))
    for k,title in groups:
        d = result[k]
        if not d["n"]:
            continue
        for key,label in contrasts:
            z = d["contrast"][key]
            lo,hi = z["ci975"]
            lines.append(f"|{title}|{label}|{d['n']}|{z['gain']:+.2%}|[{lo:+.2%}, {hi:+.2%}]|"
                         f"{z['plus']} / {z['minus']}|{z['new']} / {z['cleared']}|")
    lines += ["", "完整模型"+("达到" if result["promote"] else "未达到")+"预设晋级门槛。",
              "", "## 重放与健康检查", ""]
    for k,rec in result["proof"].items():
        counts = " / ".join(map(str,rec["replay_by_policy"]))
        lines.append(f"- {k} 常规支有效 {rec['valid']} / {rec['regulation']}，"
            f"有效重放按原打法、完整、消融分布为 {counts}，原支与复现均无效 {rec['invalid_both']} 组。"
            f"金棋无效 {rec['gold_invalid']} 局。")
    lines += ["", "第 4 支按棋阵轮换复现前三种方案，每域每种各 8 阵，不重复计样本。"
              "任一支有效时检查双方命令、全场位置速度、门分、警报、终态和控制器输出一致。"
              "同一批次顺序复算各局的网络动作。两两健康的敏感性分析见 summary.json。"]
    return "\n".join(lines)+"\n"


def main():
    if read(SEAL)!=seal():
        raise ValueError("deployment model or protocol changed")
    if (OUT/"summary.json").exists():
        raise FileExistsError("evaluation completed")
    with bound():
        groups,proof = {},{}
        for tag in SETS:
            groups[tag],proof[tag] = metrics.archive(tag)
        report = evaluate(groups,proof)
    report["protocol"] = digest(SEAL)
    (OUT/"review.md").write_text(render(report),"utf8")
    save(OUT/"summary.json",report)
    print("primary",report["primary"],"promote",report["promote"],flush=True)


if __name__=="__main__":
    main()
