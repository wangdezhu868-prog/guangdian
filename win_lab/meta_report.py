"""Format the meta-selector results as Chinese comparison tables."""
import json
from pathlib import Path

NAMES={"fixed":"固定训练冠军","minimax":"最坏对手线性规划","fictitious_play":"虚拟对局自博弈",
       "ucb":"UCB1","thompson_decided":"Thompson Sampling","bayes_response":"贝叶斯最佳回应",
       "extra_trees":"首帧 ExtraTrees"}


def report(data,path):
    pct=lambda x:f"{100*x:.1f}%"
    lines=["# 七种选法的实战表回放","",
           f"训练固定冠军为 **{data['train_best']}**。主协议涉及 {data['train_physical_games']} 场不同的筛选比赛和 "
           f"{data['test_physical_games']} 场不同的确认比赛。每个算法查同一份真实仿真战果表。"
           "同一源比赛可能分别从红白两方进入统计。随机出招或打乱赛程不会增加新的物理比赛。",""]
    for name,section in (("已建模的四种对手",data),("未建模的两种对手",data["unseen_opponent_types"])):
        lines.extend(["## "+name,"",
            "| 选法 | 首遇确胜 | 首遇待称重 | 首遇中性积分 | 最难对手积分 | 相对固定冠军的积分差 95% 区间（百分点） | 同一隐藏对手第 2–4 盘积分 |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for method,first in section["first_encounter"].items():
            later=section["repeated"][method]
            a,b=first["difference_vs_fixed_ci"]
            lines.append(f"| {NAMES[method]} | {pct(first['win'])} | {pct(first['pending'])} | {pct(first['points'])} | "
                         f"{pct(first['worst_opponent'])} | [{100*a:+.1f}, {100*b:+.1f}] | {pct(later['points_games_2_to_4'])} |")
        lines+=["","每个待称重结果占 0.5 的中性积分；积分另列于确胜右侧。首遇按布局聚类重抽，"
                "确认集由 20 个独立布局组成。后列为同一隐含策略连续四盘时，第 2–4 盘的平均值。",""]
    lines.extend(["## 训练产生的混合分布","",
        "| 算法 | "+" | ".join(data["arms"])+" |","|---|"+"---:|"*len(data["arms"])])
    for k,p in (("精确线性规划",data["minimax"]),("4096 轮虚拟对局",data["fictitious_play"]["row"])):
        lines.append("| "+k+" | "+" | ".join(map(pct,p))+" |")
    lines.extend(["",f"虚拟对局的训练矩阵最佳回应差距为 {100*data['fictitious_play']['training_best_response_gap']:.2f} 个百分点。"
            "该量取列方经验策略下行方最好的收益与行方经验策略下最坏收益之差。","",
            f"固定冠军在确认中首遇四类对手的中性积分为 {pct(data['first_encounter']['fixed']['points'])}。"
            f"UCB 在四盘协议第 4 盘选 {data['train_best']} 的比例为 "
            f"{pct(data['repeated']['ucb']['choices_by_game'][3][data['arms'].index(data['train_best'])])}；"
            f"贝叶斯最佳回应对应比例为 {pct(data['repeated']['bayes_response']['choices_by_game'][3][data['arms'].index(data['train_best'])])}。"
            "两个方法使用了赛后更新。少量赛后结果对初始偏好的影响可以很小，名次相同需结合实际选择频率解读。"
            "首遇结果和重复协议第 1 盘的微小差异来自有限赛程随机化。","",
            "[实验协议及上车接口](../meta_protocol.md) · [完整概率、分对手结果与四盘轨迹](meta_algorithms.json)"])
    path.write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    directory=Path(__file__).with_name("results")
    report(json.loads((directory/"meta_algorithms.json").read_text(encoding="utf8")),directory/"meta_results.md")
