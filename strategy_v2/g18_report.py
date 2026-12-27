"""Secondary forecast diagnostics, report and portable recount. Never feeds back into the locked G18 gate."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import csv
from io import StringIO
from strategy_v2.g18_run import ROOT,OUT,read,put,check,sha,KEEP
from strategy_v2.g18_live import HORIZONS
from strategy_v2.g18_recount import verify
from strategy_v2.g15_package import write_zip


def forecast(d):
    # Only the first three targets are directly observed if a veto leaves PPO in control.
    seen=(d["offered"]>0)&d["valid"].all(1)
    take=(d["route"]>0)&d["valid"].all(1)
    with np.load(OUT/"predictions.npz",allow_pickle=False) as z:
        train=(z["first"]>0)&(z["fold"]<4)
        prior=z["reaction"][train].mean(0).reshape(3,14)
    y=d["reaction"][take].reshape(-1,3,14)
    p=d["response"][take].reshape(-1,3,14)
    e=d["expected"][take,:2]
    out=dict(opportunities=int(seen.sum()),active_interventions=int(take.sum()),horizons=[])
    if take.any():
        out.update(predicted=e.mean(0).tolist(),actual=d["outcome"][take,:2].mean(0).tolist(),
            mse=((e-d["outcome"][take,:2])**2).mean(0).tolist())
        for j,t in enumerate(HORIZONS):
            q=y[:,j]
            v=p[:,j]
            prior_j=prior[j]
            live=q[:,12]>.5
            report=dict(seconds=round(.15*t,2),live=int(live.sum()),changed=int(q[:,13].sum()),
                        p_live=float(v[:,12].mean()),p_changed_live=float(v[:,13].mean()))
            for name,pred in (("model",v),("prior",np.broadcast_to(prior_j,v.shape))):
                a={}
                for key,index in (("original",0),("intervention",6)):
                    x=q[:,index:index+6]
                    f=pred[:,index:index+6]
                    a[key+"_accuracy"]=float((f.argmax(1)==x.argmax(1)).mean())
                    a[key+"_brier"]=float(((x-f)**2).sum(1).mean())
                a["joint_brier"]=float(((q[:,13]-pred[:,13])**2).mean())
                if live.any():
                    a["conditional_brier"]=float(((q[live,13]-pred[live,13]/np.maximum(pred[live,12],1e-8))**2).mean())
                report[name]=a
            out["horizons"].append(report)
    # Co-active change interpretation only. No claims of reading actual thought.
    out["timing"]={}
    for stage in (20,24):
        m=take&(d["route"]==stage)
        out["timing"][str(stage)]=dict(n=int(m.sum()),net=int(d["outcome"][m,0].sum()),flags=int(d["outcome"][m,1].sum()))
    return out


def forecast_csv(d):
    buf=StringIO(newline="")
    fields=["board","noise","role","side","taken","seconds","actual_original","actual_intervention",
            "predicted_original","predicted_intervention","actual_live","changed_joint","p_live","p_changed_joint"]
    w=csv.writer(buf)
    w.writerow(fields)
    for i in np.flatnonzero((d["route"]>0)&d["valid"].all(1)):
        for offset,y,p in zip(HORIZONS,d["reaction"][i].reshape(3,14),d["response"][i].reshape(3,14)):
            w.writerow([int(d["board"][i]),int(d["noise"][i]),KEEP[d["role"][i]],int(d["side"][i]),int(d["route"][i]),
                        round(.15*offset,2),int(y[:6].argmax()),int(y[6:12].argmax()),int(p[:6].argmax()),int(p[6:12].argmax()),
                        int(y[12]),int(y[13]),float(p[12]),float(p[13])])
    return buf.getvalue().encode("utf-8-sig")


def render(s,f):
    main=s["groups"]["all"]
    win=main["wins"]
    flag=main["flags"]
    base,candidate=win["totals"]
    missing=main["scheduled"]-main["n"]
    verdict="满足预登记的人工复核条件，未自动部署" if s["review"] else "没有满足全部预登记条件，默认 PPO 保持不变"
    reason={"complete":"有无效起点","repeat":"重放不一致","capacity":"仿真容量或健康检查异常",
            "interval":"主区间下限未高于零","flags":"风险局数增加","strata":"至少一个物理域或执色没有正增益"}
    failed="、".join(reason[k] for k,v in s["criteria"].items() if not v)
    caution=("未通过项为"+failed+"。") if failed else ""
    txt=f"""# G18 金球 · 用对手反应预估筛选换线机会

**{main['n']} 个有效配对起点，PPO {base} 胜，G18 {candidate} 胜。净胜差 {win['net']:+d} 局，胜率差 {win['pp']:+.3f} 个百分点，按棋阵重抽的 95% 区间 [{win['ci'][0]:+.3f}, {win['ci'][1]:+.3f}]。{verdict}。** {caution}

[预登记](plan.json) · [原始逐局摘要](pairs.csv) · [预测和真实反应](forecast.csv) · [完整统计](report.json) · [独立复算](recount.json)

标准和随机物理各 96 阵，每阵四个不同控制器和红白换色。雷达供对手使用，我方以相机观察对手，双方共享定位。每个起点完整运行 PPO 与 G18 各两次，合计 6,144 条轨迹。主检验只取每种控制器首条轨迹。60 秒内率先单独得分为胜，同时得分与未得分均计非胜。

## 换线收益和风险

G11 视觉提出 {main['offers']} 次首次换线机会，G18 在 3.00 秒执行 {main['early']} 次，在 3.60 秒执行 {main['late']} 次。记录中否决 {s['rejected']} 次。G18 挽回 {win['plus']} 局，损失 {win['minus']} 局。风险标记从 {flag['totals'][0]} 局变为 {flag['totals'][1]} 局，增加 {flag['plus']} 局、解除 {flag['minus']} 局，标记率差 {flag['pp']:+.3f} 个百分点，区间 {flag['ci']}。标记来自模拟裁判，不直接等于现场判罚。

| 分层 | 介入 / 有效 | PPO 胜 → G18 胜 | 风险局 | 胜率差及 95% 区间，百分点 |
| --- | ---: | ---: | ---: | ---: |
"""
    for key,label in (("all","全部"),("fixed","标准物理"),("noise","扰动物理"),("red","执红"),("white","执白"),*((k,k) for k in KEEP)):
        row=s["groups"][key]
        w,r=row["wins"],row["flags"]
        txt+=f"| {label} | {row['early']+row['late']} / {row['n']} | {w['totals'][0]} → {w['totals'][1]} | {r['totals'][0]} → {r['totals'][1]} | {w['pp']:+.3f} {w['ci']} |\n"
    txt+=f"""
每域各按 96 个完整棋阵有放回重抽 16,384 次，同一棋阵的八个起点始终绑定。主比较有 {missing} 个无效起点，若将它们各按净胜差 ±1 处理，总净胜范围是 [{win['net']-missing:+d}, {win['net']+missing:+d}] 局。分层仅用于诊断。

## 对手原本会怎么走，换线后怎样改变

换线前用两条条件路径预测对手接下来的速度指令主轴方向。PPO 路径是保持原路的操作参照，G18 路径为执行原视觉换线。方向按停、朝我方、朝对方、负 Y、正 Y、已终局六类统计。对手未来指令从未作为当前输入。

只看实际执行且双方有效的 {f['active_interventions']} 个起点。方向准确率包含已终局类。方向变化事件要求两条路径仍在比赛且方向不同。Brier 误差以单个二元事件计算，越低越好，基准取训练棋阵实际类别频率。

| 换线后 | 两条仍有效 | 对手方向改变 | 保持原路方向准确率，模型 / 先验 | 换线后方向准确率，模型 / 先验 | 变化事件 Brier，模型 / 先验 |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for q in f["horizons"]:
        model,prior=q["model"],q["prior"]
        pct=lambda k:f"{model[k]*100:.1f}% / {prior[k]*100:.1f}%"
        txt+=f"| {q['seconds']:.2f} s | {q['live']} | {q['changed']} | {pct('original_accuracy')} | {pct('intervention_accuracy')} | {model['joint_brier']:.4f} / {prior['joint_brier']:.4f} |\n"
    if f.get("predicted"):
        txt+=f"""
在同一批已实际执行的介入中，模型预计每次纯胜率变化 {f['predicted'][0]*100:+.2f}、风险率变化 {f['predicted'][1]*100:+.2f} 个百分点，实测分别为 {f['actual'][0]*100:+.2f} 和 {f['actual'][1]*100:+.2f}。这两项针对被模型筛选的子集，不能替代全起点净胜率。
"""
    txt+=f"""
未执行的换线没有对应的真实干预轨迹，本次无法在这些起点判断否决是否正确，也不能声称优于原 G11。方向变化可能来自空间碰撞、堵挡或策略反应，不能直接证明成功诱骗。G18 只替换一次换线时机，不构成整场多步最优规划。

## 实验完整性

PPO 和 G18 各两次，记录字段存在任何字节差异的起点分别为 {s['drift'][0]}、{s['drift'][1]} 个。未干预 {s['free_pass']} 个起点均核对了同局命令、位置、技能及终局。两个控制器重放不作为额外样本。采用 stable294_guarded.install 和原 294 mm 双车设置，每次运行的峰值与健康标记见 report.json。当前结论只适用于上述金球仿真，未测量常规赛平局分布或真实车辆。

[训练记录](fit.json) · [模型与阈值选择方案](training.json) · [变化概率数据](forecast.json)
"""
    return txt.encode("utf8")


def publish(d,s,root=OUT):
    recount=verify(root)
    put(root/"recount.json",recount)
    f=forecast(d)
    put(root/"forecast.json",f)
    put(root/"forecast.csv",forecast_csv(d))
    put(root/"report.md",render(s,f))
    files=("plan.json","report.json","pairs.csv","recount.json","forecast.json","forecast.csv","report.md","fit.json","training.json")
    body={k:(root/k).read_bytes() for k in files}
    body["recount.py"]=(ROOT/"g18_recount.py").read_bytes()
    write_zip(root/"g18_recount.zip",body,"recount.py")
    put(root/"verified.json",dict(protocol=s["protocol"],files={k:sha(root/k) for k in (*files,"g18_recount.zip")},
        sources={k:sha(ROOT/k) for k in ("g18_report.py","g18_recount.py")}))
