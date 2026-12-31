"""Render the archived game records into the match interpretation."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

from .league import BASE,NEW,OUT

NAMES=dict(direct="直接抢棋",raid="首步去对门",scatter="首步打散",wall="首步推长边",
           poach="持续清对方球门",intercept="中场截取",sweep="连续扫长边",lock="比分切换锁边")


def load(phase):
    obj=json.loads((OUT/(phase+".json")).read_text(encoding="utf8"))
    with (OUT/(phase+".csv")).open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    expected=set(obj["seeds"])
    return obj,[r for r in rows if int(r["seed"]) in expected]


def pct(x):
    return f"{100*x:.1f}%"


def interval(bounds):
    return f"[{pct(bounds[0])}, {pct(bounds[1])}]"


def mean_edge(rows,p):
    records=[]
    counts=Counter()
    for row in rows:
        for side,other in (("red","white"),("white","red")):
            if row[side]!=p or row[other] not in BASE: continue
            records.append(json.loads(row["edge"]))
            counts.update(json.loads(row[side+"_completed"]))
    final=[r["checkpoints"]["120"]["long_count"] for r in records]
    return dict(cases=len(records),mean_final_long=round(statistics.mean(final),2),max_final_long=max(final),
                max_long=max(r["max_long"] for r in records),max_any=max(r["max_any"] for r in records),
                aggregate_completed=counts)


def main():
    screen,screen_rows=load("screen")
    confirm,cf_rows=load("confirm")
    stress,st_rows=load("stress")
    chosen=json.loads((OUT/"selection.json").read_text(encoding="utf8"))
    lead,runner=chosen["new"][:2]
    inc=chosen["incumbent"]
    edge={p:mean_edge(screen_rows,p) for p in NEW+BASE}
    (OUT/"edge_summary.json").write_text(json.dumps(edge,indent=2),encoding="utf8")
    lines=[]
    def add(s=""): lines.append(s)
    add("# 哪种四面推棋战术更容易赢")
    add()
    add(f"筛选、确认及材质压力测试共 {len(screen_rows)+len(cf_rows)+len(st_rows)} 场常规赛。"
        f"其中 {sum(v['regulation_ties'] for v in (screen,confirm,stress))} 场常规赛平局，均依规则另起棋阵进入金球。"
        f"三个阶段共有 {sum(v['unresolved'] for v in (screen,confirm,stress))} 场加赛后仍待称重。"
        "此处的胜、负纳入金球结果。积分率将待称重场记半分。")
    add()
    add("## 相同对手池的表现")
    add()
    add(f"筛选用 {len(screen['seeds'])} 个棋阵，事先按规则选定新战术“{NAMES[lead]}”“{NAMES[runner]}”和历史基准“{NAMES[inc]}”。"
        f"确认用另 {len(confirm['seeds'])} 个棋阵且候选已冻结。每个策略对四个历史对手等权，均交换红白。")
    add()
    add("| 策略 | 筛选积分率 | 确认赛胜／待称重／负 | 确认积分率及布局 95% 区间 | 常规赛胜／平／负 | 场均得分／失分 | 最弱对局及积分率 |")
    add("|---|---:|---:|---:|---:|---:|---|")
    for p in screen["ranking"]:
        prefix=f"| {NAMES[p]} | {pct(screen['table'][p]['points_rate'])} |"
        if p not in confirm["table"]:
            add(prefix+" — | — | — | — | — |")
            continue
        s=confirm["table"][p]
        r="／".join(map(str,s["regulation_WDL"]))
        add(prefix+f" {s['win']}／{s['mass_pending']}／{s['loss']} | {pct(s['points_rate'])} {interval(s['seed_ci'])} | "
            f"{r} | {s['mean_score']:.2f}／{s['mean_against']:.2f} | "
            f"{NAMES[s['worst_opponent']]} {pct(s['worst_points'])} |")
    add()
    for label,obj in (("标准场",confirm),("低板面摩擦场",stress)):
        d=obj["screen_winner_vs_incumbent"]
        delta=d["points_difference"]*100
        a,b=(v*100 for v in d["seed_paired_ci"])
        add(f"{label}中，冻结新首选“{NAMES[lead]}”较冻结历史基准“{NAMES[inc]}”的积分率相差 "
            f"**{delta:+.1f} 个百分点**，按同一棋阵比较的 95% 自助区间为 [{a:+.1f}, {b:+.1f}] 个百分点。"
            +("区间跨过零，现有独立棋阵仍允许双方接近或换序。" if a<=0<=b else
              "该区间内的差值方向一致。"))
        add()
    if "poach" in confirm["table"]:
        totals=Counter()
        flags=Counter()
        for row in cf_rows:
            for side,other in (("red","white"),("white","red")):
                if row[side]=="poach" and row[other] in BASE:
                    done=json.loads(row[side+"_completed"])
                    totals.update(done)
                    flags.update({k:1 for k,v in done.items() if v})
        n=confirm["table"]["poach"]["n"]
        add(f"持续清门的 {n} 个标准场观察视角中，{flags['clear_goal']} 局完成过清门路线、"
            f"{flags['return']} 局完成过回送己门路线。累计完成 {totals['clear_goal']} 次清门、"
            f"{totals['return']} 次回送。动作次数按车心走完路线计，进出门分数按棋子的最终实际位置计。")
        add()
    add("## 新战术互克")
    add()
    add("下表为同一独立确认集、双方换边的赛果积分率。每格 40 个颜色观察视角。"
        "本表单独覆盖持续执行的对手，和上面的四种共同后续控制器划分开统计。")
    add()
    add("| 已冻结候选 | "+" | ".join(NAMES[p] for p in NEW)+" |")
    add("|---|"+"---:|"*len(NEW))
    for p in (lead,runner):
        d=confirm["against_new_tactics"][p]
        add(f"| {NAMES[p]} | "+" | ".join(pct(d["by_opponent"][op]) for op in NEW)+" |")
    add()
    add("## 连续把棋推到墙边")
    add()
    for p in ("sweep","wall"):
        e=edge[p]
        add(f"筛选中“{NAMES[p]}”的 {e['cases']} 个换边视角，终场平均 {e['mean_final_long']:.2f} 枚、"
            f"最高 {e['max_final_long']} 枚在两条长边的一枚棋直径净空内。"
            f"任一控制步记录的长边峰值为 {e['max_long']} 枚，合计四壁的峰值为 {e['max_any']} 枚。")
        add()
    c=edge["sweep"]["aggregate_completed"].get("sweep_edge",0)
    sw=screen["table"]["sweep"]
    wins,draws,losses=sw["regulation_WDL"]
    add(f"连续扫边共完成 {c} 次扫边路线，筛选赛果积分率为 {pct(screen['table']['sweep']['points_rate'])}。"
        f"常规赛 {wins} 胜、{draws} 平、{losses} 负，场均自身 {sw['mean_score']:.2f} 分；"
        f"赛制胜场中的 {sw['win']-wins} 场来自重摆后的金球。"
        "棋靠墙可能妨碍对手得分，也可能让本方难以重新入位；终场只有各色棋完整进入自己球门才计分。")
    add()
    add("## 如何复查")
    add()
    add("查 [确认集逐局记录](confirm.csv) 的 red、white、winner、method 与 ot_seed 可复盘常规与金球。"
        "双方质量不同可按实测质量裁定未决场；质量相同需要继续金球。"
        "各策略的待称重样本胜率上下界、败率和逐对手成绩见 [确认汇总](confirm.json)。"
        "筛选及压力的原始数据见 [筛选逐局](screen.csv)、[压力逐局](stress.csv) 和 [压力汇总](stress.json)。"
        "传感器假设、积分规则、种子和环境参数见 [实验设计](实验设计.md)。")
    (OUT/"战术联赛结果.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
