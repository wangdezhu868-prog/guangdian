"""Human-readable report, alias checks, standalone decompositions and self-verifying offline package."""
from pathlib import Path
from strategy_v2.fuse294_gold import ROOT,OUT,PLANS,KEEP,sha,put,read,check
from strategy_v2.fuse294_gold_recount import recount
from strategy_v2.g15_package import write_zip


def line(name,q):
    w,r=q["win"],q["alert"]
    fmt=lambda v:f"{v['totals'][0]} → {v['totals'][1]}"
    ci=w["ci"]
    effect="无样本" if ci is None else f"{w['pp']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    return f"| {name} | {q['n']} / {q['total']} | {fmt(w)} | {w['plus']} / {w['minus']} | {w['net']:+d} | {effect} | {fmt(r)} |\n"


TABLE="""
| 比较 | 有效 / 排定 | 纯胜局 | 救回 / 失胜 | 净胜差 | 胜率差及 95% 区间，百分点 | 风险局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""


def render(s):
    g=s["comparisons"]
    primary=g["primary"]["all"]
    w=primary["win"]
    a=primary["alert"]
    ct="主区间下界高于零" if w["ci"][0]>0 else "主区间上界低于零" if w["ci"][1]<0 else "主区间包含零，未确认提升"
    verdict="已达到人工复核条件" if s["review"] else "未通过全部预登记条件"
    alias=sum(v for tag in s["proof"].values() for arm in tag.values() for person in arm["alias_differences"].values() for v in person.values())
    txt=f"""# 常规赛平局后，G18 能否提高整场胜率

**固定 whole 常规打法，仅在实际打平时把原 PPO 换成 G18。{primary['n']} 个有效整场起点中 {primary['draw'][0]} 局打平，整场纯胜 {w['totals'][0]} → {w['totals'][1]}，净胜差 {w['net']:+d} 局，胜率差 {w['pp']:+.3f} 个百分点，95% 区间 [{w['ci'][0]:+.3f}, {w['ci'][1]:+.3f}]。{ct}。{verdict}，未自动启用。**

[预登记](plan.json) · [逐局对照](pairs.csv) · [完整统计](report.json) · [独立复算](recount.json)

复用 fuse294 原有常规与金球赛程，常规策略和 G18 模型不再训练。两边加赛均从对应的新金球棋阵开局，独立重置。常规不是平局时，金球赛果和风险均不参与整场计分。这里检验的是已知常规赛程上的策略迁移，应同 G18 新棋阵盲测分开阅读。

## 固定主比较和两种组合

以下三行均以 whole 常规配原 PPO 金球为基准。每行只在两条选定常规轨迹都健康的起点上配对。次比较和探索结果只作诊断。
"""
    names=("主比较 · whole + G18","次比较 · mean_gate + G18","探索 · fused + G18")
    labels=("primary","secondary","exploratory")
    txt+=TABLE
    for label,name in zip(labels,names):
        txt+=line(name,g[label]["all"])
    txt+=f"""
风险按全场我方至少一次仿真违规标记计局。主比较原来无标记、改后有标记 {a['plus']} 局，反向 {a['minus']} 局，风险率差 {a['pp']:+.3f} 个百分点，区间 {a['ci']}。仿真风险尚未经过真实裁判验证。

## 整场净增由哪部分带来

先只替换常规打法，仍按原 PPO 金球计分。然后在新常规打法实际打平的起点换成 G18。两步在同一行、同一组起点上计算，净增之和等于组合结果。

| 新常规 | 直接获胜 | 真平局 | 加赛胜局 | 先换常规贡献 | 再换金球贡献 | 102 秒后常规有标记局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for name,label in zip(PLANS,labels):
        q=g[label]["all"]
        pair=lambda k:f"{q[k][0]} → {q[k][1]}"
        txt+=f"| {name} | {pair('direct')} | {pair('draw')} | {pair('gold_wins')} | {q['reg_only']:+d} | {q['gold_only']:+d} | {pair('post102')} |\n"
    txt+="""
## 分别固定三种常规打法

下表每行左右两侧使用相同常规打法。只在真正的常规平局中替换金球。专看平局的行仅统计加赛期风险。由于无需再限制基准 whole 有效，分母有可能与上表不同。
"""
    txt+=TABLE
    for p in PLANS:
        txt+=line(p+" · 整场",g[p+"_gold_substitution"]["all"])
        txt+=line(p+" · 只看平局",g[p+"_draw"]["all"])
    txt+="""
| 新常规 | 共同打平 | 仅 whole 打平 | 仅新常规打平 | 均没打平 |
| --- | ---: | ---: | ---: | ---: |
"""
    for p,entry in s["overlap"].items():
        entries=[f"{entry[k]['n']} 局，金球差 {entry[k]['gold_net']:+d}" for k in ("both","whole_only","other_only","neither")]
        txt+="| "+p+" | "+" | ".join(entries)+" |\n"
    txt+="""
均未打平的行即使单独跑金球净增明显，也不改变这两条常规策略的整场胜负。

## 干预时机

| 场景 | 未出现机会 | 否决 | 3 秒换线，救回 / 失胜 | 3.6 秒换线，救回 / 失胜 |
| --- | ---: | ---: | ---: | ---: |
"""
    for p,z in s["phase"].items():
        name="全部金球" if p=="gold" else p+" 平局"
        text=lambda k:f"{z[k]['n']} 局，{z[k]['gain']} / {z[k]['loss']}"
        txt+=f"| {name} | {z['unchanged']['n']} | {z['veto']['n']} | {text('early')} | {text('late')} |\n"
    txt+="""
G18 在原 G11 的首次视觉换线机会预测对手两条可能的指令路径、净胜差和风险差。接受或否决后不再干预。未执行的换线没有实际对照轨迹，无法判定否决是否正确。

## 稳健性与八个原始角色
"""
    txt+=TABLE
    for name,k in (("标准物理","fixed"),("扰动物理","noise"),("执红","red"),("执白","white"),("三常规均有效","common"),("十条常规均健康","all_ten")):
        txt+=line("主比较 · "+name,g["primary"][k])
    for label,name in zip(labels[1:],PLANS[1:]):
        for view,key in (("标准","fixed"),("扰动","noise"),("共同有效","common"),("十路健康","all_ten")):
            txt+=line(name+" + G18 · "+view,g[label][key])
    for op in KEEP:
        txt+=line("主比较 · "+op,g["primary"][op])
    txt+=line("所有起点单独跑金球",g["gold"]["all"])
    txt+=line("只保留四种金球控制器",g["gold"]["distinct_gold"])
    txt+=f"""
进入金球后，八种常规对手共用四套控制器。br2、mirror 和 defender 共用 BR2，buzzer、raid 和 shadow 共用同一套规则。两域两条实际金球路径按别名核对命令、位姿和终局等字段，出现差异的起点字段合计 {alias} 个。主比较始终保留原八种常规入口。四种控制器等权这一行保留 PPO、BR2、BR3 和 raid，用于检验纯加赛结果对角色权重是否敏感，不能代替整场分母。

## 完整性

192 阵按标准与随机物理分层，各域 96 阵。每次重抽整阵，同时保留八个对手角色与双方执色。16,384 次重抽得到配对差的 95% 百分位区间。主比较、次比较、探索对照各自因常规健康检查缺失的起点数和缺失局一律按 ±1 胜计算的净胜范围如下。
"""
    for name,label in zip(PLANS,labels):
        q=g[label]["all"]
        txt+=f"\n- {name} 缺失 {q['missing']} 局，范围 {q['win']['missing_bounds']} 胜。\n"
    txt+="""
全部 3,072 个金球起点都保留 PPO 与 G18 两条完整实际展开。新 PPO 所有起点的比分、胜方、健康、有效性、风险计数、进球时间和技能量均与旧存档逐项一致。旧 PPO 不含完整动作历史，无法比较其逐拍轨迹。本次对两条新路径另外检查介入前一致性、同拍对手指令和未介入局全程一致性。裁判按首球单方得分判胜，同时得分和未进球计非胜。

双车宽 294 mm，采用带容量保护的求解器，共享定位，我方相机观察对手、对手可用雷达。结果限仿真，未验证真实相机误差、轮地打滑、机械偏差及现场裁判。
"""
    return txt.encode("utf8")


def publish(s,folder=OUT):
    check(s==read(folder/"report.json"),"Saved report")
    put(folder/"recount.json",recount(folder))
    put(folder/"report.md",render(s))
    names=("plan.json","pairs.csv","report.md","report.json","recount.json","engine.json")
    body={k:(folder/k).read_bytes() for k in names}
    body["recount.py"]=(ROOT/"fuse294_gold_recount.py").read_bytes()
    write_zip(folder/"fuse294_gold.zip",body,"recount.py")
    put(folder/"verified.json",dict(protocol=s["protocol"],files={k:sha(folder/k) for k in (*names,"fuse294_gold.zip")},
        sources={k:sha(ROOT/k) for k in ("fuse294_gold_recount.py","fuse294_gold_report.py")}))
