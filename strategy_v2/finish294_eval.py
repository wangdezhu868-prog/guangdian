"""CPU-only verification of 36 s controller memory and complete paired games."""
import numpy as np

from strategy_v2.finish294_trial import (
    ARMS,SETS,OUT,SEAL,seal,metric,bound,read,sha,blind,SHIFT_PROPOSE,predict,choose_command)
from strategy_v2.pulse_data import save


def memory_audit(d):
    """Recompute routing in canonical policy order, independent of the worker's memory object."""
    ids = predict(d["x"][:,0,0],d["plan"][:,0,0],method="cart")
    gate = blind(d["x"][:,0,0],d["plan"][:,0,0],"blind")>0
    if not np.array_equal(d["action"][:,2,0]>0,gate):
        raise ValueError("blind eligibility mismatch")
    if d["action"][~gate,2,:3].any():
        raise ValueError("blind opened after a declined first choice")
    if not np.array_equal(d["y"][~gate,2],d["y"][~gate,0]):
        raise ValueError("inactive blind did not continue whole")
    if not np.array_equal(d["y"][ids==0,1],d["y"][ids==0,0]):
        raise ValueError("CART chose whole but control differs")
    for j in range(3):
        x,p = d["x"][:,1,j],d["plan"][:,1,j]
        np.testing.assert_array_equal(choose_command(ids,SHIFT_PROPOSE(x,p)),d["action"][:,1,j])
        x,p = d["x"][:,2,j],d["plan"][:,2,j]
        np.testing.assert_array_equal(np.where(gate,blind(x,p,"blind"),0),d["action"][:,2,j])
    return ids,gate


def evaluate():
    groups,proof = {},{}
    with bound() as mem:
        for j,tag in enumerate(SETS):
            d,info = metric.archive(tag)
            mem.check((j+1)*4)
            raw,_ = metric.read_archive(tag,"play")
            cart,gate = memory_audit(raw)
            ok = d["external"]&d["valid"].all(1)
            info.update(cart=np.bincount(cart[ok],minlength=3).tolist(),
                        blind_open=int(gate[ok].sum()),blind_closed=int((~gate[ok]).sum()),
                        blind_late_after_closed=int(raw["action"][ok&~gate,2,1:3].sum()))
            groups[tag],proof[tag] = d,info
            del raw
        rows = list(groups.values())
        report = dict(protocol=sha(SEAL),proof=proof,primary=metric.table(rows),
            selfplay=metric.table(rows,False,True),regulation=metric.table(rows,True,True),
            paired={ARMS[j]:metric.table(rows,pair=j) for j in (1,2)},
            **{k:metric.table([v]) for k,v in groups.items()})
    report["promote"] = {k:v["ci975"][0]>0 and v["new"]<=v["cleared"]
          for k,v in report["primary"]["contrast"].items()}
    return report


def render(report):
    lines = ["# 36 秒选择整套控制器的完整对抗", "",
      "原策略在早中盘不额外干预。CART 仅在 36 秒选择一次整场控制器，"
      "随后按同一控制器在 36、60、90 秒的真实观测计算当时请求。"
      "另一候选使用去掉新增反应分布通路的网络，36 秒请求为零时全程延续原策略，"
      "请求非零时允许在 60 和 90 秒重新决策。后两次之间互不限制。"
      "各支均保留 9.6 秒运动保护和 102、105、111 秒的相同终盘控制器。",
      "", "外部八种对手按真实常规胜负与共用的 PPO 金棋计胜。金棋未决不计胜。"
      "警报按局统计且只在实际加赛时加入加赛警报。内部四种对手只看常规。",
      "", "|范围|方案|胜 / 平 / 负|胜率|差值|97.5% 区间|警报局|新增 / 消除|",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
    names = {"whole":"原策略","cart36":"CART","blind36":"首步准入"}
    for k,title in (("primary","两域外部"),("fixed","固定"),("noise","扰动"),
                    ("regulation","外部常规"),("selfplay","内部常规")):
        section = report[k]
        for key,w in section["arms"].items():
            d = section["contrast"].get(key)
            gain,interval,alert = "—","—","—"
            if d:
                lo,hi = d["ci975"]
                gain,interval,alert = f"{d['gain']:+.2%}",f"[{lo:+.2%}, {hi:+.2%}]",f"{d['new']} / {d['cleared']}"
            lines.append(f"|{title}|{names[key]}|{w['win']} / {w['tie']} / {w['loss']}|{w['rate']:.2%}|"
                         f"{gain}|{interval}|{w['alerts']}|{alert}|")
    lines += ["", "主比较采用两域外部对手、四支均能评分的相同起点。每域按完整棋阵配对重采样 "
       "16384 次，两个候选分别与原策略比较并使用 Bonferroni 双侧 97.5% 区间。"
       "下界为正、警报局净数不增加、有效重放一致才达到晋级条件。", ""]
    for key,v in report["promote"].items():
        lines.append(f"- {names[key]}{'达到' if v else '未达到'}晋级条件。")
    lines += ["", "## 执行和复核", ""]
    for k,d in report["proof"].items():
        controllers = " / ".join(map(str,d["cart"]))
        lines.append(f"- {k} 外部共同有效组的 CART 选择原策略、早盘树、首版 GRU 依次为 {controllers}。"
          f"首步准入开启 {d['blind_open']} 局，关闭 {d['blind_closed']} 局，关闭后续请求 {d['blind_late_after_closed']} 次。"
          f"常规支有效 {d['valid']} / {d['regulation']}，有效复现 {d['verified']} 组，原始轨迹一致 {d['raw_equal']} 组。"
          f"金棋无效 {d['gold_invalid']} 局。")
    lines += ["", "每域 24 阵，按棋阵轮换复现三种控制器，重复支不计入样本。"
        "每个重放槽位从 36 秒独立重建记忆。离线核对重放顺序和按策略恢复后的标准顺序，"
        "均应给出同样的控制请求。更多健康检查、棋阵聚类区间和两两有效敏感性分析见 summary.json。"]
    return "\n".join(lines)+"\n"


def main():
    if read(SEAL)!=seal():
        raise ValueError("deployment seal changed")
    if (OUT/"summary.json").exists():
        raise FileExistsError("report exists")
    report = evaluate()
    (OUT/"review.md").write_text(render(report),"utf8")
    save(OUT/"summary.json",report)
    print("primary",report["primary"],"promote",report["promote"],flush=True)


if __name__=="__main__":
    main()
