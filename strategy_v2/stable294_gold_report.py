"""Concise Chinese report with a separate CSV verification package. No CUDA."""
from io import BytesIO
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import csv
import json
from strategy_v2.stable294_gold import OUT,ROOT,ROLES,put,digest,load,check
from strategy_v2.stable294_gold_recount import recount


def line(label,q):
    w,v=q["wins"]
    x,y=q["alert"]
    ci=q.get("ci")
    val="无可比局" if not ci else f"{q['pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
    return f"| {label} | {q['n']} / {q['total']} | {w} → {v} | {q['plus']} / {q['minus']} | {q['delta']:+d} | {val} | {x} → {y} |\n"


TABLE="""
| 对照 | 有效 / 排定 | 纯胜 | 救回 / 牺牲 | 净胜差 | 胜率差及 95% 区间，百分点 | 风险局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""


def pathways(folder,s):
    """Separate assignment into gold from winning gold, using every scheduled key."""
    with (folder/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    result={}
    for key in ("both","whole_only","safe_net_only","neither","missing"):
        result[key]=dict(n=0,valid=0,changed=0,plus=0,minus=0,delta=0)
    layouts={k:{} for k in ("whole","safe_net")}
    for r in rows:
        common=int(r["whole_valid"]) and int(r["safe_net_valid"])
        group=("neither","whole_only","safe_net_only","both")[int(r["whole_draw"])+2*int(r["safe_net_draw"])] if common else "missing"
        q=result[group]
        q["n"]+=1
        if not (int(r["ppo_valid"]) and int(r["vision_valid"])):
            continue
        delta=int(r["vision_win"])-int(r["ppo_win"])
        q["valid"]+=1
        q["changed"]+=int(bool(int(r["route"])))
        q["plus"]+=int(delta>0)
        q["minus"]+=int(delta<0)
        q["delta"]+=delta
        for name in layouts:
            b=int(r["board"])
            layouts[name][b]=layouts[name].get(b,0)+int(r[name+"_draw"])*delta
    check(sum(v["delta"] for v in result.values())==s["groups"]["gold"]["all"]["delta"],"Full gold decomposition")
    dispersion={}
    for name,lay in layouts.items():
        check(result["both"]["delta"]+result[name+"_only"]["delta"]==s["groups"][name]["common"]["delta"],"Draw allocation")
        check(sum(lay.values())==s["groups"][name]["all"]["delta"],"Layout decomposition")
        dispersion[name]=dict(positive=sum(n>0 for n in lay.values()),negative=sum(n<0 for n in lay.values()),
                              zero=sum(not n for n in lay.values()),largest_positive=max(lay.values()),largest_negative=min(lay.values()))
    from strategy_v2.stable294_gold_alias import sensitivity
    return dict(flow=result,layout=dispersion,exploratory=sensitivity(rows))


def render(s,flow):
    g=s["groups"]
    a,b,c=[g[k]["all"] for k in ("whole","safe_net","gold")]
    t=g["whole_draw"]["all"]
    if s["eligible_gold"]!=s["total"]:
        verdict="有金球起点失效，本轮不能据此采用新策略。"
    elif a["ci"][0]>0:
        verdict="固定 whole 的整场胜率差区间下限高于零。"
    elif a["ci"][1]<0:
        verdict="固定 whole 的整场胜率差区间上限低于零。"
    else:
        verdict="固定 whole 的整场胜率差区间包含零，未确认提升。"
    safe=a["alert"][1]-a["alert"][0]
    txt=f"""# 金球换线在真实常规平局中的价值

**保留 whole 常规策略，只在常规打平后替换金球策略，{a['n']} 个有效起点净增 {a['delta']:+d} 胜，差 {a['pp']:+.3f} 个百分点，整阵 95% 区间 [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]。整场出现仿真风险标记的局数变化 {safe:+d}。{verdict}** 默认策略未改动。

[登记](registration.json) · [逐局表](pairs.csv) · [完整口径](report.json) · [独立复算](recount.json)

使用已完成的 stable294 常规对抗原始结果。首表每行常规打法相同，两列分别接原 PPO 金球和冻结的 G17 视觉金球。旧棋阵此前用于常规实验，按新登记做迁移检验，不并入原 G17 盲测。每局从新的金球棋阵独立开球，没有继承常规局末态。

## 只替换金球能带来多少胜局
"""
    txt+=TABLE
    for key,name in (("whole","whole 整场 · 主比较"),("whole_draw","whole 打平后"),("safe_net","safe_net 整场"),
                    ("safe_net_draw","safe_net 打平后"),("gold","全金球起点")):
        txt+=line(name,g[key]["all"])
    txt+=f"""
whole 常规直接拿下 {a['regwins']} 局，另有 {a['draws']} 局真平，其中有效加赛 {t['n']} 局。金球纯胜 {t['wins'][0]} → {t['wins'][1]}。上述两项之和为整场纯胜。换成 safe_net 后，常规胜 {b['regwins']}、平 {b['draws']}。两种常规打法共同有效 {s['both_valid']} 局。共同打平 {s['both_draws']} 局，仅 whole 打平 {s['draw_overlap']['1']} 局，仅 safe_net 打平 {s['draw_overlap']['2']} 局。

整场风险按本车常规或实际进入的金球期至少出现一次仿真标记计一局。whole 在新加赛中使 {a['added']} 场由无标记转为有标记，{a['removed']} 场反向变化。风险率差 {a['alert_pp']:+.3f} 个百分点，区间 {a['alert_ci']}。仿真标记未折算为裁判判罚。

## 分母、失效和常规组合

保留所有 3,072 个外部起点。whole 常规无效 {a['reginvalid']} 局，需加赛而加赛无效 {a['goldinvalid']} 局。safe_net 对应 {b['reginvalid']} 和 {b['goldinvalid']}。每个缺失起点按最坏或最好 ±1 胜计算，整场净胜差的保守范围分别为 {a['missing_bounds']}、{b['missing_bounds']} 局。下表前四行始终只换金球。后三行改变常规策略，使用共同有效起点，作描述性比较。
"""
    txt+=TABLE
    for k in ("whole","safe_net"):
        txt+=line(k+" · 两常规均有效",g[k]["common"])
        txt+=line(k+" · 十个常规分支全有效",g[k]["all_regular_healthy"])
    for k,label in (("safe_vs_whole","whole → safe_net，同 PPO 金球"),
                    ("safe_vision_vs_whole","whole + PPO → safe_net + G17"),
                    ("safe_vs_whole_vision","whole → safe_net，同 G17 金球")):
        txt+=line(label,g["cross"][k])
    txt+="""
## 哪些加赛真正改变了整场结果

下表按常规是否打平划分全部起点。末两行的加赛收益只作对照，不能直接加给两种常规策略。共同打平行同时适用于两种常规，在比较两种常规打法时会相互抵消。

| 常规情况 | 起点 | 有效金球 | 介入 | 金球救回 / 牺牲 | 金球净胜差 |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for k,label in (("both","共同打平"),("whole_only","仅 whole 打平"),("safe_net_only","仅 safe_net 打平"),
                    ("neither","均未打平"),("missing","常规至少一条无效")):
        v=flow["flow"][k]
        txt+=f"| {label} | {v['n']} | {v['valid']} | {v['changed']} | {v['plus']} / {v['minus']} | {v['delta']:+d} |\n"
    for k,v in flow["layout"].items():
        txt+=f"\n按完整棋阵汇总，{k} 有 {v['positive']} 阵净增胜、{v['negative']} 阵净失胜、{v['zero']} 阵持平。单阵净胜差在 {v['largest_negative']:+d} 至 {v['largest_positive']:+d} 局之间。\n"
    txt+="""
## 换线时机

| 场景 | 保持原路 | 3.00 秒介入，救回 / 牺牲 | 3.60 秒介入，救回 / 牺牲 |
| --- | ---: | ---: | ---: |
"""
    for key,name in (("gold","全部金球"),("whole","whole 平局"),("safe_net","safe_net 平局")):
        q=s["timing"][key]
        counts=lambda stage:f"{q[stage]['n']} 局，{q[stage]['plus']} / {q[stage]['minus']}"
        txt+=f"| {name} | {q['0']['n']} | {counts('20')} | {counts('24')} |\n"
    txt+="""
触发阶段由当时观测决定，早改与晚改不构成随机对照。收益只计算完整策略与 PPO 的同一起点差。

## 对手、角色和物理条件
"""
    txt+=TABLE
    for field,title in (("fixed","标准物理"),("noise","随机物理"),("red","执红"),("white","执白")):
        for key in ("whole","safe_net"):
            txt+=line(title+" · "+key,g[key][field])
    for key in ROLES:
        txt+=line(key+" · whole 整场",g["whole"][key])
    txt+=line("全金球 · 去掉 mirror 和 defender",g["gold"]["six"])
    alias=sum(sum(v.values()) for p in s["archive"].values() for v in p["br2_aliases"].values())
    four=flow["exploratory"]
    txt+=f"""
八个常规角色中，br2、mirror、defender 在金球期共用 BR2 权重。逐域逐控制器复核三者的原始七项终局记录，相对 br2 的不一致字段数为 {alias}。登记的六角色行只去掉这两个别名。另经代码和历史档案复查，buzzer、raid、shadow 在金球期还会共用同一套规则。主比较仍保留八个常规角色各自不同的平局入口。

**事后诊断**　仅对全金球起点将四种控制器各计一次，保留 buzzer、br3、ppo、br2。{four['n']} 局纯胜 {four['wins'][0]} → {four['wins'][1]}，净增 {four['delta']:+d} 胜，差 {four['pp']:+.3f} 个百分点，区间 {four['ci']}。这项诊断不参与晋级，不替换原始分母。分层不用于重新选模型。

## 可追溯性

两域分别使用 96 个棋阵、8 个对手角色、红白换色，每域按原顺序运行 1,536 路。双方 294 mm，共享定位。我方用相机观察对手，对方可用雷达。本次没有旋转棋阵，与 G17 原对称专项的对手观测条件不同。冻结的视觉策略仅在 3.00 秒或 3.60 秒依据本车历史和相机轨迹做一次合法换线。没有采用 4.20 秒解围。不同模型未另训练。
"""
    for tag,p in s["archive"].items():
        txt+=f"\n- {tag} 的 PPO 与原存档的七项数据逐局匹配。两条策略未介入的 {p['stable_passes']} 个起点，全部有效采样的位姿、速度指令、技能和终局记录一致。\n"
    txt+="""
每个起点实际展开两次，没有把不换线的 PPO 标签直接复制给候选。60 秒内单方先得分才计胜，同时得分和未得分都计非胜。按标准和随机物理分别每次重抽 96 个完整棋阵，16,384 次重抽得到配对差值的百分位区间。常规得分从终停棋子位置复核，金球从首球时刻位置复核。保存的是仿真结果，实车与现场裁判尚未验证。
"""
    return txt.encode("utf8")


def publish(s,folder=OUT):
    check(s==load(folder/"report.json"),"Report data changed")
    rec=recount(folder)
    put(folder/"recount.json",rec)
    flow=pathways(folder,s)
    put(folder/"pathways.json",flow)
    put(folder/"report.md",render(s,flow))
    archive={k:(folder/k).read_bytes() for k in ("pairs.csv","registration.json","report.json","report.md","recount.json","pathways.json")}
    archive["recount.py"]=(ROOT/"stable294_gold_recount.py").read_bytes()
    archive["SHA256.json"]=json.dumps({k:sha256(v).hexdigest() for k,v in archive.items()},indent=2).encode("utf8")
    stream=BytesIO()
    with ZipFile(stream,"w") as z:
        for k in sorted(archive):
            z.writestr(ZipInfo(k),archive[k],compress_type=ZIP_DEFLATED)
    with TemporaryDirectory(dir=folder) as tmp:
        with ZipFile(stream) as z:
            z.extractall(tmp)
        check(rec==recount(Path(tmp)),"Archive recount")
    put(folder/"stable294_gold.zip",stream.getvalue())
    proof={"source":digest(ROOT/"stable294_gold_report.py"),"recount":digest(ROOT/"stable294_gold_recount.py"),
           "sensitivity":digest(ROOT/"stable294_gold_alias.py"),
           "files":{k:digest(folder/k) for k in ("report.json","report.md","pairs.csv","registration.json","recount.json","pathways.json","stable294_gold.zip")}}
    put(folder/"verified.json",proof)
