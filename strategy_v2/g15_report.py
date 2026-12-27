"""Fixed G15 paired estimands, resampling whole base layouts."""
import csv
import io
import numpy as np
from strategy_v2.g15_plan import (OUT,NAMES,ARMS,RIVALS_,LAYOUTS,lock,save,digest,checked,read)
from strategy_v2.g12_report import Score,immutable
from strategy_v2.g15_audit import evaluate


def repeat_ref(a):
    return np.where(a==0,1,a)


def compare(d,arms,info,proof):
    score=Score(d)
    score.groups["strong"]=np.isin(d["opponent"],[RIVALS_.index(k) for k in ("raid","buzzer")])
    rec={name:score.compare(a) for name,a in arms.items()}
    vis=arms["vision"]
    transitions={}
    for name in ("vision","keep","extra"):
        a=arms[name]
        rec[name+"_vs_repeat_requested"]=score.compare(a,(a!=0).astype(int),False)
        if name=="vision":
            continue
        rec[name+"_vs_vision"]=score.compare(a,vis)
        rec[name+"_vs_vision_repeat"]=score.compare(repeat_ref(a),repeat_ref(vis),False)
        rows={}
        for left,right in ((2,0),(2,3),(0,2),(3,2)):
            k=(vis==left)&(a==right)&d["keep"]
            i=np.flatnonzero(k)
            v=d["win"][i,left]
            y=d["win"][i,right]
            original=d["win"][i,repeat_ref(vis)[k]]
            alt=d["win"][i,repeat_ref(a)[k]]
            rows[ARMS[left]+"_to_"+ARMS[right]]=dict(n=len(i),layouts=len(set(d["board"][k])),
                changed_command=int(d["movement"][k,0].sum()),wins=[int(v.sum()),int(y.sum())],
                gain=int((y>v).sum()),loss=int((y<v).sum()),
                repeat_net=int((alt-original).sum()),
                gain_both=int(((y>v)&(alt>original)).sum()),loss_both=int(((y<v)&(alt<original)).sum()))
        checked(sum(r["n"] for r in rows.values())==rec[name+"_vs_vision"]["all"]["changed"],"Unexpected transition")
        transitions[name]=rows
    checks=dict(complete=proof["complete"]==LAYOUTS)
    for name in ("keep","keep_vs_vision"):
        q=rec[name]
        main=q["all"]
        checks[name+"_lower"]=main["estimate"]["ci"][0]>0.
        checks[name+"_signs"]=all(q[t]["estimate"]["delta"]>0 for t in ("main","random","red","white","A","B","strong"))
        checks[name+"_risk"]=main["risk"][1]<=main["risk"][0]
    for key in ("keep_vs_repeat_requested","keep_vs_vision_repeat"):
        checks[key]=rec[key]["all"]["estimate"]["delta"]>=0.
    return dict(comparisons=rec,transitions=transitions,
        symmetry={name:score.symmetry(arms[name]) for name in ("vision","keep","extra")},
        checks=checks,eligible_for_review=all(checks.values()),proof=proof)


def records(root,d,arms,info):
    table=io.StringIO(newline="")
    score=Score(d)
    results={key:score.result(a) for key,a in arms.items()}
    for i in score.i:
        row=dict(board=d["board"][i],domain=("main","random")[d["domain"][i]],variant="AB"[d["orientation"][i]],
                 side=("red","white")[d["side"][i]],opponent=RIVALS_[d["opponent"][i]],included=int(d["keep"][i]),
                 delay=d["delay"][i],movement20=int(d["movement"][i,0]),movement24=int(d["movement"][i,1]))
        for k,v in info.items():
            row[k]=int(v[i]) if k not in ("keep_score","extra_score","vision_score") else float(v[i])
        for key,arm in arms.items():
            _,flag,t,out=results[key]
            row[key+"_arm"]=ARMS[arm[i]]
            row[key+"_outcome"]=("win","loss","both","unscored")[out[i]]
            row[key+"_seconds"]=round(float(t[i]),6)
            row[key+"_flag"]=int(flag[i])
        if i==0:
            writer=csv.DictWriter(table,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    immutable(root/"pairs.csv",table.getvalue().encode("utf-8-sig"))
    values={**arms,**info,**{key:d[key] for key in ("board","domain","side","orientation","opponent")},"included":d["keep"]}
    file=root/"choices.npz"
    if not file.exists():
        np.savez_compressed(file,**values)
    with np.load(file,allow_pickle=False) as f:
        checked(set(f)==set(values) and all(np.array_equal(f[k],v) for k,v in values.items()),"Choices changed")
    return dict(csv=digest(root/"pairs.csv"),choices=digest(file))


def sentence(row):
    z=row["estimate"]
    return f"{z['pp']:+.3f} [{z['ci'][0]:+.3f}, {z['ci'][1]:+.3f}]"


def report_text(r):
    c=r["comparisons"]
    main=c["keep_vs_vision"]["all"]
    q=main["estimate"]
    decision="达到人工复核门槛，未自动部署" if r["eligible_for_review"] else "未达到晋级门槛，继续保留原 PPO"
    title=f"主候选相对原视觉 {main['wins'][0]} → {main['wins'][1]} 胜，胜率差 {sentence(main)} 个百分点。{decision}。"
    if r["fixture"]:
        title="仅供 G12 程序回放测试。无 G15 盲测结论。"
    out=f"""# 金球 G15 · 是否应该坚持原路线

**{title}**

[实验方案](plan.json) · [完整数据](report.json) · [逐起点对照](pairs.csv)

48 个新基准棋阵各展开两物理环境、两种场地朝向、红白双方和五种对手。每个起点共享四条原始分支，分别是原 PPO、原样重放、第 3.00 秒改线、第 3.60 秒改线。任一支数值失效时移除该基准棋阵全部 40 个起点。纳入 {q['layouts']} 个基准棋阵，共 {main['n']} 个起点。

原视觉采用 G11 的视觉策略，取消 G12 的 100 mm 额外限制，仍要求可行且未被估计为持有己棋。主候选仅能推迟原视觉第 3.00 秒的请求。推迟后继续 PPO，第 3.60 秒再按原视觉决定是否换线。扩展候选还可以在原视觉没有请求时提早换线，属于次要探索。每局至多换线一次。

## 全部起点配对

胜率差单位为百分点。方括号是 16,384 次整棋阵重抽的 95% 区间。风险局指己方出现任一仿真违规标记的局，不能直接解释为裁判判罚。

| 参照 → 候选 | 参照胜 → 候选胜 | 早 / 晚换线 | 净增胜及胜率差 | 风险局 | 
| --- | ---: | ---: | --- | ---: |
"""
    for key,title in (("vision","PPO → 原视觉"),("keep","PPO → 主候选"),("keep_vs_vision","原视觉 → 主候选"),
                      ("extra","PPO → 扩展"),("extra_vs_vision","原视觉 → 扩展")):
        a=c[key]["all"]
        out+=f"| {title} | {a['wins'][0]} → {a['wins'][1]} | {a['early']} / {a['late']} | {int(a['estimate']['delta']):+d}，{sentence(a)} | {a['risk'][0]} → {a['risk'][1]} |\n"
    rep=c["repeat"]["all"]
    out+=f"""
原样重放相对首次 PPO 有 {rep['gain']} 局转胜，{rep['loss']} 局转非胜。主候选与原视觉相比更换了 {main['changed']} 条分支，救回 {main['gain']} 局，牺牲 {main['loss']} 局。若两策略在调用 PPO 时都以重放作为延续，主候选相对原视觉为 {sentence(c['keep_vs_vision_repeat']['all'])} 个百分点。若仅在主候选实际介入处将 PPO 参照替换为重放，主候选相对 PPO 为 {sentence(c['keep_vs_repeat_requested']['all'])} 个百分点。

## 改线的机会成本

仅在两种策略选择不同路线时比较。早改与坚持原路这些动作可能在首拍发出相近速度，单列第一拍相对原 PPO 的速度向量差超过 50 mm/s 的局数。两参照同向指使用首次或重放 PPO 均观察到同向变化。若两策略分别选早改和晚改，无 PPO 分支可替换，此项只重复同一次比较。

| 策略 | 原视觉 → 候选 | 局数 | 首拍有差 | 救回 / 牺牲 | 两参照同向救回 / 牺牲 |
| --- | --- | ---: | ---: | ---: | ---: |
"""
    for key,name in (("keep","主候选"),("extra","扩展")):
        for move,row in r["transitions"][key].items():
            move=move.replace("race","早改").replace("late","晚改").replace("ppo","原路").replace("_to_"," → ")
            out+=f"| {name} | {move} | {row['n']} | {row['changed_command']} | {row['gain']} / {row['loss']} | {row['gain_both']} / {row['loss_both']} |\n"
    out+="\n## 对手与镜像\n\n| 条件 | 起点 | PPO / 视觉 / 主候选 / 扩展胜局 | 主候选减视觉，百分点 | 扩展减视觉，百分点 |\n| --- | ---: | ---: | --- | --- |\n"
    entries=(("strong","raid + buzzer"),("main","标准"),("random","随机"),("red","红"),("white","白"),
      ("A_red","A 红"),("B_white","B 白"),("A_white","A 白"),("B_red","B 红"),
      ("random_delay","随机有延迟"),("random_immediate","随机无延迟"),*(("op_"+k,k) for k in RIVALS_))
    for key,label in entries:
        if key not in c["keep"]:
            continue
        wins=" / ".join(str(c[k][key]["wins"][1]) for k in ("ppo","vision","keep","extra"))
        out+=f"| {label} | {c['keep'][key]['n']} | {wins} | {sentence(c['keep_vs_vision'][key])} | {sentence(c['extra_vs_vision'][key])} |\n"
    out+="""
A 为原场，B 旋转 180° 并翻转棋色。A 红对应 B 白，A 白对应 B 红。raid 与 buzzer 在旧 G12 中给 PPO 更高压力，作为预先指定的联合压力测试。次组与分层未做多重检验校正，不直接据此挑选部署版本。所有结果均来自固定角度、294 mm 双方车宽、共享定位和相机观测对手的仿真。未用实车检验。
"""
    return out.encode("utf8")


def write(root,dry,protocol):
    d,arms,info,proof=evaluate(dry,protocol)
    r=compare(d,arms,info,proof)
    r.update(fixture=dry,protocol=protocol,files=records(root,d,arms,info))
    save(root/"report.json",r)
    immutable(root/"report.md",report_text(r))
    return r


if __name__=="__main__":
    protocol=lock()
    checked(read(OUT/"preflight.json")["protocol"]==protocol,"Missing preflight")
    r=write(OUT,False,protocol)
    for k,rows in r["comparisons"].items():
        z=rows["all"]
        print(k,z["wins"],z["risk"],sentence(z),flush=True)
    print("Eligibility",r["checks"],flush=True)
