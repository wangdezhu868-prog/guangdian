"""Human-readable study and audit tables for the frozen two-gold rematch."""
import csv
import io
import numpy as np

NAMES = {"whole":"原策略","cart36":"CART","blind36":"首步准入"}
ROLE = ("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
STAGE = ("基础","示意","拉开","逼回","换翼","直攻","兑现","回撤","守门","掩护")
REQUEST = ("续","攻","诱","逼","换")
CONTROLLER = ("原策略","早盘树","首版 GRU")


def points(x):
    return f"{100*x:+.2f}"


def signed(v):
    return f"{v:+g}"


def interval(c):
    return f"[{points(c[0])}, {points(c[1])}]"


def merged(records,groups):
    d = {k:np.concatenate([v[k] for v in records.values()]) for k in
         ("board","cart","action","gate","side","role","phase","move","live","score")}
    z = {k:np.concatenate([v[k] for v in groups.values()]) for k in groups["fixed"]}
    ok = z["valid"].all(1)&z["external"]
    return {k:v[ok] for k,v in d.items()},{k:v[ok] for k,v in z.items()}


def render(report,records,groups):
    d,z = merged(records,groups)
    p = report["primary"]
    c = p["contrast"]["cart36"]
    r = p["arms"]
    assert len(d["cart"])==p["n"]
    gate = "达到" if report["passes"]["cart36"] else "未达到"
    lines = ["# 36 秒控制器复验 · 两张金棋", "",
        f"固定与扰动各 24 个新棋阵，外部八种对手共同有效 **{p['n']} / 768** 个起点。"
        f"原策略加权胜率 {r['whole']['win_rate']:.2%}，CART {r['cart36']['win_rate']:.2%}。"
        f"配对变化 **{points(c['gain'])} 个百分点**，97.5% 区间 {interval(c['ci975'])} 个百分点。"
        f"整场警报局净变化 {signed(c['net_alerts'])}。**CART {gate}本次预设标准。**","",
        "这轮保持原有模型、动作接口、避碰、终盘策略与金棋控制器不变。原策略在早中盘延续原控制。"
        "CART 在 36 秒选择一次原策略、早盘树或首版 GRU，之后按该控制器在 36、60、90 秒的"
        "真实局部观测重新决策。首步准入使用去掉新增反应分布通路的网络，36 秒请求为零时不再介入。"
        "后者仅作次要对照。所有方案在 102、105、111 秒按当时局面交回同一终盘控制器。","",
        "## 主比较与扰动敏感性","",
        "|范围|方案|起点|加权胜 / 平 / 负|胜率|相对原策略变化，百分点|97.5% 区间，百分点|警报局|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for title,section in (("外部合并",p),("固定外部",report["fixed"]),("扰动外部",report["noise"]),
                          ("外部仅常规",report["regulation"]),("内部仅常规",report["selfplay"])):
        for key,row in section["arms"].items():
            b = section["contrast"].get(key)
            delta = points(b["gain"]) if b else "—"
            bounds = interval(b["ci975"]) if b else "—"
            lines.append(f"|{title}|{NAMES[key]}|{section['n']}|{row['wins']:g} / {row['ties']:g} / {row['losses']:g}|"
                       f"{row['win_rate']:.2%}|{delta}|{bounds}|{row['alerts']:g}|")
    lines += ["","只有常规平局才使用两张金棋。分别计胜和是否出现整场警报，再对这两种结果各取等权均值。"
        "例如一胜一负贡献 0.5 胜、0.5 负，仍占一个起点。金棋仍平不计胜，任何所需金棋无效都排除该支。"
        "警报包括撞击、顶压和重置，按局取有无，也可能产生半局。两次加赛都执行原 PPO。"
        "内部四种自博弈对手只报告常规结果。","",
        "## 胜场变化来自哪里","",
        "|对原策略|常规胜场差|金棋一胜场差¹|金棋二胜场差¹|加赛净贡献²|等权总差|警报局差|胜率差 95% 区间，百分点|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,b in p["contrast"].items():
        a1,a2 = [q["contrast"][k] for q in report["coins"]]
        assert a1["net_wins"]+a2["net_wins"]==2*b["net_wins"]
        lines.append(f"|{NAMES[k]}|{b['reg']:+d}|{signed(a1['net_wins'])}|{signed(a2['net_wins'])}|"
               f"{signed(b['from_gold'])}|{signed(b['net_wins'])}|{signed(b['net_alerts'])}|{interval(b['ci95'])}|")
    lines += ["","¹ 两列各自指只使用该张金棋时的**全场**胜场差，共用同一批有效起点。"
        "² 加赛净贡献为等权总差减去常规胜场差，包含新增和失去的常规平局。"
        "一个常规胜局变为加赛胜局时，常规项与加赛项会相互抵消。","",
        "|策略|进入加赛|两张金棋改变胜负指标的起点|撞击 / 顶压 / 重置次数，等权|",
        "|---|---:|---:|---:|"]
    for j,(k,row) in enumerate(r.items()):
        switches = int(np.count_nonzero(z["coins"][:,j,0]!=z["coins"][:,j,1]))
        events = " / ".join(f"{q:g}" for q in row["events"])
        lines.append(f"|{NAMES[k]}|{row['gold_calls']}|{switches}|{events}|")
    lines += ["","## 真实控制分支","",
          "|36 秒选定的控制器|起点|实际请求过|胜率变好 / 变差的起点|净胜场差|警报局差|",
          "|---|---:|---:|---:|---:|---:|"]
    for j,title in enumerate(CONTROLLER):
        mask = d["cart"]==j
        a = d["action"][mask,1,:3]
        delta = z["win"][mask,1]-z["win"][mask,0]
        risk = z["alert"][mask,1]-z["alert"][mask,0]
        lines.append(f"|{title}|{mask.sum()}|{(a>0).any(1).sum()}|{(delta>0).sum()} / {(delta<0).sum()}|"
                     f"{signed(delta.sum())}|{signed(risk.sum())}|")
    lines += ["","这些是模型主动筛出的子群，不能用于比较哪个控制器总是更强。"
        f"首步准入有 {d['gate'].sum()} 个起点在 36 秒提出非零战术请求。底层控制可以立即撤销或改向。"
        "逐局变化见 [cases.md](cases.md)，全体起点见 [game_rows.csv](game_rows.csv)。"
        "表格同时保留无效起点，复算时只纳入共同有效的对应组。","",
        "## 复验范围和健康检查","",
        "固定域起始种子 61,010,000，扰动域 61,020,000。对每个起点分别用原编号加 800,000 与 "
        "1,600,000 生成两张金棋。每阵两种执方和所有对手一起归入同一簇。每域分别按棋阵有放回"
        "重采样 16,384 次，两域每次先合计胜场差再除以合计有效起点。两种候选沿用双侧 97.5% "
        "区间，要求胜率差下界为正、整场警报局净数不增、有效复现一致。每种候选只对原策略做配对。"
        "单一金棋、单域、两两有效以及内部常规都是敏感性分析。","",
        "第 4 支按棋阵轮流复现前三支，不计入样本。执行端逐拍比对全场位置、速度与双方指令。"
        "离线还按原随机槽位和恢复的策略顺序复算请求，检查同选择轨迹、结算门分以及约束容量。"]
    for name,meta in report["proof"].items():
        lines.append(f"- {name} 常规支健康 {meta['valid']} / {meta['regulation']}，"
          f"有效复现 {meta['verified']}，两支都无效 {meta['invalid_both']}，"
          f"原始逐拍记录一致 {meta['raw_equal']} / 576。两批金棋无效 {meta['gold_invalid']} / 768。"
          f"三阶段仿真报告耗时合计 {meta['seconds']:.1f} 秒。")
    lines += ["","模拟引擎与对手库和旧实验相同，未测试陌生策略、不同金棋控制器或实车。"
        "这次单独复验不与旧实验合并。","",
        "## 离线复算","", "解压便携包后，在包含脚本和逐局证据的目录运行以下命令。","",
        "~~~powershell","python -I -B rematch294_recheck.py","~~~","",
        "只需 Python 与 NumPy。脚本从常规结算和两张金棋逐局重建胜、平、负、整场警报及区间。"
        "便携证据包含重放核对标志，没有完整物理状态流，不能据此独立重演物理或模型推理。"
        "原机保留常规每 150 ms 的双方指令、位置、门分及计划阶段和两批金棋结算。","",
        "原机可用 `python -B -m strategy_v2.rematch294_eval` 核验现有全量归档。"
        "预注册启动入口为 `python -B -m strategy_v2.rematch294_trial all`，拒绝覆盖旧批次。"]
    return "\n".join(lines)+"\n"


def csvtext(records,groups):
    """Spreadsheet-readable companion. One row per start, including excluded starts."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf,lineterminator="\n")
    fixed = ["物理条件","棋阵","本车","对手","范围","四支共同有效","复现对象","原始轨迹一致",
             "CART 所选控制器","首步准入开启"]
    for j in ("一","二"):
        fixed += ["金棋"+j+v for v in ("编号","预演结果","本车预警次数","健康位")]
    cols = ["36秒请求","60秒请求","90秒请求","自家门分","对方门分","常规健康位","常规预警次数",
            "实际进入金棋","金棋一对应整场胜","金棋二对应整场胜","等权胜场","等权预警局"]
    writer.writerow(fixed+[v+" "+k for v in NAMES.values() for k in cols])
    roles = ROLE+("read","press","chase","returner")
    for tag,a in records.items():
        z = groups[tag]
        for i,board in enumerate(a["board"]):
            ext = bool(z["external"][i])
            side = a["side"][i]
            row = ["固定" if tag=="fixed" else "扰动",board,"红白"[side],roles[a["role"][i]],
                   "外部" if ext else "内部常规",int(z["valid"][i].all()),list(NAMES.values())[a["repeat"][i]],
                   int(a["raw_match"][i]),CONTROLLER[a["cart"][i]],int(a["gate"][i])]
            for j in range(2):
                if ext:
                    w = a["gold_winner"][i,j]
                    h = a["gold_health"][i,j]
                    row += [a["gold_board"][i,j],"无效" if h else "未决" if w<0 else "胜" if w==side else "负",
                            int(a["gold_fouls"][i,j,side].sum()),h]
                else:
                    row += [""]*4
            for k in range(3):
                row += [REQUEST[x] for x in a["action"][i,k,:3]]+list(a["score"][i,k])
                row += [a["health"][i,k],int(a["risk"][i,k].sum())]
                row += [int(ext and z["reg_draw"][i,k]) if z["regular"][i,k] else ""]
                row += [int(w) for w in z["coins"][i,k]] if ext and z["valid"][i,k] else ["",""]
                row += [z["win"][i,k],z["alert"][i,k]] if z["valid"][i,k] else ["",""]
            if len(row)!=len(fixed)+3*len(cols):
                raise ValueError("CSV column count")
            writer.writerow(row)
    return "\ufeff"+buf.getvalue()


def cases(report,records,groups):
    d,z = merged(records,groups)
    lines = ["# CART 相对原策略的逐局变化","",
        "按起点列出任一张金棋导致两种策略胜负指标不同的局面，包含两张结果抵消的情况。"
        "两张都显示相同结果可能因为常规已决，表内分数是静止后常规结算，自家在前。"
        "两张结果先后对应 +800000 与 +1600000。警报为两种完整比赛的警报指示均值。","",
        "三个请求依次对应 36、60、90 秒。续为延续，攻为直攻，诱为诱离，逼为逼回后照旧，"
        "换为观察到回撤后尝试换翼。阶段列为首次非零请求后 9.6 秒内真实发生的策略阶段，"
        "长轴位移为前 3 秒本车净移动，正数朝向对手门区。过程也受避碰或接触影响。","",
        "|阵 / 执方 / 对手|控制器|请求|首次请求及实际阶段|3 秒位移 mm|原分数与两结果|新分数与两结果|胜场差|警报 原→新|",
        "|---|---|---|---|---:|---|---|---:|---:|"]
    diff = z["win"][:,1]-z["win"][:,0]
    use = np.flatnonzero((z["coins"][:,1]!=z["coins"][:,0]).any(1))
    for i in sorted(use,key=lambda i:(-diff[i],d["board"][i],d["role"][i],d["side"][i])):
        act = d["action"][i,1,:3]
        assert act.any()
        j = np.flatnonzero(act)[0]
        steps = d["phase"][i,1,j]
        labels = "→".join(STAGE[q] for q in steps[np.r_[True,np.diff(steps)!=0]])
        def text(k):
            a,b = d["score"][i,k]
            s = "".join("胜" if w else "平" if t else "负" for w,t in zip(
                z["coins"][i,k],z["coin_draws"][i,k]))
            return f"{a}∶{b} {s}"
        lines.append(f"|{d['board'][i]} / {'红白'[d['side'][i]]} / {ROLE[d['role'][i]]}|"
            f"{CONTROLLER[d['cart'][i]]}|{''.join(REQUEST[a] for a in act)}|{(36,60,90)[j]} 秒 {labels}|"
            f"{d['move'][i,1,j,0]:+d}|{text(0)}|{text(1)}|{signed(diff[i])}|"
            f"{z['alert'][i,0]:g}→{z['alert'][i,1]:g}|")
    lines += ["",f"{len(use)} 个涉及变化的起点分布在 {len(np.unique(d['board'][use]))} 个棋阵。"
        "同阵样本相关。以上为事后描述，后续重规划和终盘也会改变输赢。"]
    return "\n".join(lines)+"\n"
