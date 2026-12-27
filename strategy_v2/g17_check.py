"""Independent registered G17 recount. No fitting, no GPU and no model selection."""
import csv
from hashlib import sha256
import numpy as np
from strategy_v2.g17_run import OUT,OLD,TAGS,ARMS,SEED,RIVALS_,N,read,digest,checked


def signatures(q):
    # Invariant to piece identities and ordering. Include the rotation when checking old sets.
    x=np.rint(q[:,4:].reshape(-1,32,3)[:,:,:2]*1.e5).astype(np.int64)
    return {sha256(a[np.lexsort((a[:,1],a[:,0]))].tobytes()).hexdigest() for a in x}


def prior_boards():
    points=set()
    for g in ("g12","g15","g16","g13/ppo","g13/vision"):
        for variant in ("A","B"):
            with np.load(OUT.parent/g/("main_"+variant+".npz"),allow_pickle=False) as f:
                points.update(signatures(f["q0"]))
    return points


def check(target,dry):
    rep=read(target/"report.json")
    checked(rep["fixture"]==dry and rep["csv"]==digest(target/"pairs.csv"),"CSV provenance")
    with (target/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keys={tuple(r[k] for k in ("board","domain","variant","side","opponent")) for r in rows}
    checked(len(keys)==len(rows)==1920,"Missing paired keys")
    missing=set()
    layouts=set()
    for tag in TAGS:
        src=OLD if dry else OUT
        path=src/(tag+".npz")
        checked(rep["manifests"][tag]["digest"]==digest(path),"Raw hash")
        subset=[r for r in rows if r["domain"]+"_"+r["variant"]==tag]
        checked(len(subset)==480,"Batch count")
        with np.load(path,allow_pickle=False) as f:
            z={k:f[k] for k in ("winner","board","side","gold_time","foul_counts","override","valid","q0")}
        if tag.startswith("main"):
            shapes=signatures(z["q0"])
            checked(len(shapes)==48 and not layouts&shapes,"Repeated layout")
            layouts.update(shapes)
        missing.update(z["board"][~z["valid"].all(0)])
        for i,r in enumerate(subset):
            side=("red","white").index(r["side"])
            checked(int(r["board"])==z["board"][i]==(31710000 if dry else SEED)+(i//2)%48,"Wrong seed")
            checked(sidereq(side,z,i,r),"Color or opponent")
            route=0
            for j,t in enumerate(("20","24")):
                if float(r["legal"+t]) and not float(r["held"+t]) and float(r["adv"+t])>.08:
                    route=j+2
                    break
            checked(route==int(r["route"]),"Action threshold")
            for a,k in enumerate(ARMS):
                selected=0 if a<2 else int(r["route" if a==2 else "route_repeat"])
                raw=selected if dry and a>=2 else a
                if not dry:
                    got=np.flatnonzero(z["override"][a,i]).tolist()
                    checked(got==({0:[],2:[8],3:[12]}[selected]),"Timing")
                winner=z["winner"][raw,i]
                t=float(z["gold_time"][raw,i])
                flag=int(z["foul_counts"][raw,i,side].any())
                expected="win" if winner==side else "loss" if winner>=0 else "both" if t else "unscored"
                checked(expected==r[k+"_event"] and flag==int(r[k+"_flag"]) and t==float(r[k+"_time"]),"Endpoint")
    if not dry:
        checked(layouts.isdisjoint(prior_boards()),"Prior matching geometry")
    checked(all((int(row["board"]) in missing)==(row["included"]=="0") for row in rows),"Incomplete clusters")
    keep=[r for r in rows if int(r["included"])]
    ids=sorted({int(r["board"]) for r in keep})
    idx=np.random.default_rng(240129).integers(0,len(ids),size=(16384,len(ids)))
    for name,j in (("primary",0),("repeat",1)):
        a,b=ARMS[j],ARMS[j+2]
        for metric,key in (("event","estimate"),("flag","risk_difference")):
            score=lambda entry,arm:int(entry[arm+"_event"]=="win") if metric=="event" else int(entry[arm+"_flag"])
            values=[]
            for code in ids:
                use=[r for r in keep if int(r["board"])==code]
                checked(len(use)==40,"Incomplete layout")
                values.append(sum(score(r,b)-score(r,a) for r in use)/40.)
            v=np.array(values)
            ci=np.percentile(v[idx].mean(1)*100.,[2.5,97.5])
            expected=rep[name]["all"][key]
            checked(np.allclose(ci,expected["ci"],atol=.000051,rtol=0.) and abs(v.mean()*100.-expected["pp"])<.000051,"Paired interval")
        for group in ("all","main","random","red","white","A","B","strong",*("op_"+s for s in RIVALS_)):
            def matches(r):
                if group=="strong":
                    return r["opponent"] in ("raid","buzzer")
                return group in ("all",r["domain"],r["side"],r["variant"],"op_"+r["opponent"])
            subset=[r for r in keep if matches(r)]
            expected=rep[name][group]
            checked(len(subset)==expected["n"],"Denominator")
            for arm,n in ((a,0),(b,1)):
                checked(sum(r[arm+"_event"]=="win" for r in subset)==expected["wins"][n],"Wins")
                checked(sum(int(r[arm+"_flag"]) for r in subset)==expected["risk"][n],"Flags")
    return dict(n=len(keep),layouts=len(ids),raw=4*len(rows),wins=rep["primary"]["all"]["wins"],
                interval=rep["primary"]["all"]["estimate"]["ci"],fixture=dry)


def sidereq(side,z,i,r):
    return side==z["side"][i]==i%2 and r["opponent"]==RIVALS_[i//96]


def report(r):
    s=r["primary"]
    q=s["all"]
    z=q["estimate"]
    rep=r["repeat"]["all"]
    if z["ci"][0]>0:
        line="纯胜率提升的区间下限高于零"
    elif z["ci"][1]<0:
        line="纯胜率下降的区间上限低于零"
    else:
        line="区间包含零，本次独立结果未确认胜率提升"
    verdict="达到人工复核条件，未自动部署" if r["eligible_for_review"] else "未满足全部晋级条件，默认 PPO 不变"
    txt=f"""# G17 金球 · 固定 G11 视觉的独立检验

**在 {q['n']} 个有效起点，首次 PPO {q['wins'][0]} 胜，视觉策略 {q['wins'][1]} 胜，差 {int(z['delta']):+d} 局。配对差 {z['pp']:+.3f} 个百分点，整棋阵 95% 区间 [{z['ci'][0]:+.3f}, {z['ci'][1]:+.3f}]。{line}。{verdict}。**

[逐局对照](pairs.csv) · [完整数据](report.json) · [预注册](plan.json) · [重放](review.html)

旧 G16 中原视觉作为探索对照，优于 PPO 57 局。G17 只检验这一候选，不将旧棋阵并入样本，不重新选模型或门槛。每局从 3.00 秒前的同一快照分别运行 PPO 和原视觉，各重复一次。原视觉使用 G11 相机估计、可行性和己棋保护，不添加 G12 的 100 mm 门槛。第 3.00 秒未提前改线时，第 3.60 秒可再决策一次，全局至多一次介入。

以 60 秒内首球单独获胜计 1，其余计 0。主比较只取首条视觉与首条 PPO。所有未介入的起点也使用真实展开，没有用事后替代来消除重放波动。净救回 {q['gain']} 局，牺牲 {q['loss']} 局。风险标记局数 {q['risk'][0]} → {q['risk'][1]}，风险率差 {q['risk_difference']['pp']:+.3f} 个百分点，区间 {q['risk_difference']['ci']}。风险标记来自仿真，不能直接当作裁判判罚。

## 两个控制器的重复运行

重复组 PPO {rep['wins'][0]} 胜，视觉 {rep['wins'][1]} 胜。两条重复轨迹仅核对稳定性，不增加独立样本数。下表记录差异起点数，主记录字节包括采样位姿、命令、技能、活动状态和终局位姿。压力近似用于复盘，不进入视觉决策。

| 两条轨迹 | 起点 | 主记录字节不同 | 胜方不同 | 首球时刻不同 | 风险计数不同 | 压力近似不同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for name,title in (("ppo","PPO 两次"),("vision","视觉两次"),("pass","未介入的 PPO 对视觉")):
        v=r["stability"][name]
        txt+=f"| {title} | {v['n']} | {v['physical_bits']} | {v['winner']} | {v['gold_time']} | {v['foul_counts']} | {v['pressure']} |\n"
    txt+="\n## 介入时机\n\n| 路线 | 起点 | 首拍速度差超过 50 mm/s | 救回 / 牺牲 | 风险变化 |\n| --- | ---: | ---: | ---: | ---: |\n"
    for name,title in (("early","3.00 秒"),("late","3.60 秒"),("pass","保持原路")):
        p=r["phases"][name]
        txt+=f"| {title} | {p['n']} | {p['changed']} | {p['gain']} / {p['loss']} | {p['risk']:+d} |\n"
    txt+="\n## 分层诊断\n\n| 条件 | 介入 / 起点 | PPO 胜 → 视觉胜 | 风险局 | 胜率差及区间，百分点 |\n| --- | ---: | ---: | ---: | --- |\n"
    for k in ("main","random","red","white","A_red","B_white","B_red","A_white","strong",*("op_"+v for v in RIVALS_)):
        a=s[k]
        txt+=f"| {k} | {a['requests']} / {a['n']} | {a['wins'][0]} → {a['wins'][1]} | {a['risk'][0]} → {a['risk'][1]} | {a['estimate']['pp']:+.3f} {a['estimate']['ci']} |\n"
    txt+="\nA 原阵，B 旋转 180° 并交换棋色，A 红对应 B 白。strong 为 raid 与 buzzer。每个棋阵共 40 个相关起点。任一分支健康检查失败即整阵剔除。区间按完整棋阵重抽 16,384 次。分层未作多重检验校正，不能根据分组重新选策略。仿真采用 294 mm 双车、共享定位与相机对手观察，实车尚未验证。\n"
    return txt.encode("utf8")
