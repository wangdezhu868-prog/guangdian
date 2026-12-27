"""Paired G13 endpoint and stage funnel. Raw unused arms never enter the policy estimate."""
import csv
import io
import numpy as np
from strategy_v2.g13_plan import (BOOT_N,LAYOUTS,BASES,RIVALS_,SIGNALS,ARMS,ROOT,OUT,checked,
                                  save,digest,folder,design)
from strategy_v2.g13_audit import evaluation
from strategy_v2.g12_report import Score,immutable


def contrast(score,a,b=0):
    table=score.compare(a,b)
    for group in table.values():
        # G12 labeled its arm IDs by time. All G13 perturbations occur at t=28.
        group.pop("early")
        group.pop("late")
        group.pop("requests")
    return table


def classify(score,arm):
    d=score.d
    f=dict(zip(SIGNALS,d["signals"].T))
    out={}
    for label,z in score.groups.items():
        k=z&score.keep
        if not k.any():
            continue
        y=d["win"]
        a=f["request"]&k
        r=d["risk"]
        b=d["board"]
        row=out[label]=dict(n=int(k.sum()),live=int((d["active"]&k).sum()),
            prefix=int((d["prefix_changed"]&k).sum()),**{key:int((v&k).sum()) for key,v in f.items()},
            both_and_feasible=int((k&f["both"]&f["feasible"]).sum()),
            before_already_11=int((k&f["both"]&f["feasible"]&~f["fresh"]).sum()),
            boards_intervened=len(set(b[a])),speed_changed=int((a&d["movement"]).sum()),
            raw_command_changes_on_pass=int((k&~a&d["movement"]).sum()),
            wins_on_requests=[int(y[a,j].sum()) for j in range(3)],flags_on_requests=[int(r[a,j].sum()) for j in range(3)],
            rescued=int(((y[:,2]>y[:,0])&a).sum()),sacrificed=int(((y[:,2]<y[:,0])&a).sum()),
            base_wins_when_alerting=int(y[k&f["both"],0].sum()),
            raw_unrequested_gain=int((y[:,2]-y[:,0])[k&~a].sum()))
        checked(row["raw_command_changes_on_pass"]==0 and np.array_equal(arm[a],np.full(a.sum(),2)),"Outside trigger")
    return out


def compute(d,base):
    score=Score(d)
    on=d["signals"][:,-1]
    arm=np.where(on,2,0)
    repeat=np.where(on,1,0)
    raw=np.ones(len(arm),int)
    comparisons=dict(vs_first=contrast(score,arm),vs_repeat_requested=contrast(score,arm,repeat),
                     raw_repeat=contrast(score,raw),raw_spoil=contrast(score,raw*2))
    main=comparisons["vs_first"]
    block=main["all"]
    funnel=classify(score,arm)
    eligibility=dict(primary=base=="ppo",complete=block["estimate"]["layouts"]==LAYOUTS,
       positive_interval=bool(block["estimate"]["ci"][0]>0),
       directions=all(main[t]["estimate"]["delta"]>0 for t in ("main","random","red","white","A","B")),
       no_risk_increase=block["risk"][1]<=block["risk"][0],
       repeat_nonnegative=comparisons["vs_repeat_requested"]["all"]["estimate"]["delta"]>=0)
    return dict(base=base,comparisons=comparisons,funnel=funnel,symmetry=score.symmetry(arm),
              checks=eligibility,eligible_for_review=all(eligibility.values()))


def csv_data(d):
    rows=[]
    for i,b in enumerate(d["board"]):
        signal=d["signals"][i]
        a=2 if signal[-1] else 0
        v=d["proposal"][i]
        row=dict(board=b,domain=("main","random")[d["domain"][i]],
            mirror="AB"[d["orientation"][i]],side=("red","white")[d["side"][i]],
            opponent=RIVALS_[d["opponent"][i]],included=int(d["keep"][i]),delay=int(d["delay"][i]),
            prefix_changed=int(d["prefix_changed"][i]),live=int(d["active"][i]),
            **dict(zip(SIGNALS,signal.astype(int))),previous=int(v[2]),proposed=int(v[3]),
            original_switch=int(v[4]),eta11=round(float(d["aff"][i,4]),6) if v[0] else "",
            command_changed=int(d["movement"][i]))
        for label,j in [*zip(ARMS,range(3)),("policy",a)]:
            t=d["time"][i,j]
            row[label+"_result"]=("win" if d["win"][i,j] else
                    ("both" if t>0 else "unscored") if d["pending"][i,j] else "loss")
            row[label+"_seconds"]=round(float(t),6)
            row[label+"_flag"]=int(d["risk"][i,j])
        rows.append(row)
    csv_text=io.StringIO(newline="")
    writer=csv.DictWriter(csv_text,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return csv_text.getvalue().encode("utf-8-sig")


def chinese(rep):
    allrows=rep["comparisons"]["vs_first"]
    z=allrows["all"]
    f=rep["funnel"]["all"]
    b=rep["base"]
    note="主比较，从原 PPO 起步" if b=="ppo" else "次要比较，从 G11 无间隙限制的视觉策略起步"
    disposition="达到人工复核门槛，未自动部署。" if rep["eligible_for_review"] else "保留原控制器。"
    if b=="vision":
        disposition="本组仅作次要比较，不替代原 PPO 主比较。"
    ci=z["estimate"]["ci"]
    q=rep["comparisons"]["vs_repeat_requested"]["all"]
    output=f"""# G13 金球 4.20 秒横向解围

**{note}。{disposition}** 共 {z['n']} 个完整起点、{z['estimate']['layouts']} 个基准棋阵。首个基线 {z['wins'][0]} 胜，单次解围策略 {z['wins'][1]} 胜。配对纯胜差 {z['estimate']['pp']:+.3f} 个百分点，95% 区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]。风险标记局数 {z['risk'][0]} → {z['risk'][1]}。

- 4.20 秒还在比赛 {f['live']} 局。距离告警 {f['warn']}，仅几何条件 {f['geometry']}，两项同时满足 {f['both']}。再要求已有技能 11 可行剩 {f['both_and_feasible']}，跳过已有或原本就拟选 11 后介入 {f['request']} 次，涉及 {f['boards_intervened']} 阵。第一拍命令向量差超过 0.05 m/s 有 {f['speed_changed']} 次。
- 在实际请求处，基线、原样重放、换线分别赢 {f['wins_on_requests'][0]}、{f['wins_on_requests'][1]}、{f['wins_on_requests'][2]} 场。相对基线救回 {f['rescued']} 场、牺牲 {f['sacrificed']} 场。未请求局承接原始记录，避免把重放波动当成效果。
- 只把请求处的参考换成重放，胜率差 {q['estimate']['pp']:+.3f} 个百分点，区间 {q['estimate']['ci']}。风险标记来自模拟器，不是比赛裁判罚分。未进入实车控制。

| 条件 | 起点 | 双条件命中 | 真正切换 | 基线胜 | 策略胜 | 差值，百分点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for k,label in (("main","标准"),("random","随机"),("red","红"),("white","白"),("A","原场 A"),("B","对称 B"),
            ("A_red","A 红"),("B_white","B 白"),("B_red","B 红"),("A_white","A 白"),("random_white","随机白")):
        r=allrows[k]
        t=rep["funnel"][k]
        output+=f"| {label} | {r['n']} | {t['both']} | {t['request']} | {r['wins'][0]} | {r['wins'][1]} | {r['estimate']['pp']:+.3f} |\n"
    output+="\n[逐起点数据](pairs.csv) · [完整统计](report.json) · [冻结协议](../plan.json)\n\n同一基准棋阵的两个物理环境、两种场地变体、五对手和两色合为一簇。共 16384 次整簇重抽。分层与对手比较均用于解释，未经多重检验校正。唯一主指标为原 PPO 组全部有效起点的 60 秒纯胜差。\n"
    return output.encode("utf8")


def main(base):
    out=folder(base)
    d,proof=evaluation(base)
    rep=compute(d,base)
    immutable(out/"pairs.csv",csv_data(d))
    rep.update(protocol=design(),proof=proof,csv=digest(out/"pairs.csv"))
    save(out/"report.json",rep)
    immutable(out/"README.md",chinese(rep))
    print("G13",base,rep["comparisons"]["vs_first"]["all"],rep["checks"])
    print("funnel",rep["funnel"]["all"])
    print("secondary control",rep["comparisons"]["vs_repeat_requested"]["all"]["estimate"])
