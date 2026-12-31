"""Render follow-up CUDA experiments from archived JSON summaries, using stdlib only."""
import argparse
import json
import os
from pathlib import Path


LABELS = {"dynamic":"继续按观测换专家","freeze_first_expert":"触发后锁定首个专家",
          "best_adaptive":"选型最佳自适应","best_switch":"选型最佳显式组合","best_fixed":"选型最佳固定",
          "best_updated_gate":"ES 更新门控","initial_gate":"同结构初始门控","fixed_poach":"固定清门",
          "direct":"直接抢分","poach":"清已得分棋","sweep":"持续扫边","guard":"护门",
          "intercept":"中场截棋","raid":"探空门","stage":"边路留身位",
          "switch_raid_return":"清门与回运组合","switch_lead_lock":"领先封边组合",
          "switch_split_score":"打散与回运组合","switch_gate_race":"双门争夺组合",
          "adaptive_clock":"随比赛时间调节","adaptive_denial":"优先压制对方收益",
          "all":"全部","seen_training":"训练见过的对手","held_opponents":"留出对手"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def link(root,path,label):
    return f"[{label}](<{Path(os.path.relpath(path,root)).as_posix()}>)"


def name(k):
    return LABELS.get(k,k)


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join("---" for _ in head)+"|"]+
                     ["| "+" | ".join(str(x) for x in r)+" |" for r in rows])


def integer(v):
    return format(int(v),",")


def rate(v):
    return "无共同有效样本" if v is None or v<0 else format(v,".1%")


def diff(item,field="points_rate_difference"):
    p,ci=item[field],item["layout_bootstrap_95"]
    if p is None or ci is None:
        return "无共同有效样本"
    return f"{100*p:+.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]"


def implication(record,field,positive,negative):
    if record[field] is None or not record.get("layout_bootstrap_95"):
        return "共同有效棋阵不足以判断方向。"
    lo,hi=record["layout_bootstrap_95"]
    if lo>0:
        return positive
    if hi<0:
        return negative
    return "区间覆盖零，现有棋阵容许两种打法各自占优。"


def winrow(label,v):
    return [label]+[integer(v[k]) for k in ("valid","wins","losses","pending_mass","invalid","overtimes")]


def time_line(seconds):
    return f"{seconds:,.1f} 秒"


def freeze_section(root):
    folder=root/"switch_trial"
    summary=load(folder/"summary.json")
    m=load(folder/"manifest.json")
    groups=summary["comparisons"]
    whole=groups["all"]
    dyn,locked=[whole["branches"][b] for b in m["branches"]]
    audit=whole["paired_trigger_and_outcome_audit"]
    conf="dynamic_minus_frozen_confirmed_win_rate"
    half="dynamic_minus_frozen_half_credit_points"
    w="confirmed_win_rate_difference"
    effect=whole[conf]
    flaws=[]
    if locked["frozen_expert_violations"]:
        flaws.append("锁定组触发后仍换过专家。此时两种干预没有按设计分离。")
    if (audit["at_least_one_triggered"]!=audit["both_triggered"] or
            audit["both_triggered"]!=audit["both_same_tick_expert_action_count"] or
            audit["max_pose_delta_tenth_mm_axis"]!=0):
        flaws.append("部分配对的触发或位姿记录不同。组间差异可能也包含干预前状态差异。")
    if flaws:
        conclusion=" ".join(flaws)
    else:
        conclusion=implication(effect,w,"继续换专家在本组棋阵获得更多明确胜场。",
                               "锁定首个专家在本组棋阵获得更多明确胜场。")
    out=["## 同一辆车在中途保留或关闭换专家",
         f"对 **{summary['model']}**，继续换专家减锁定首个专家的明确胜率差为 **{diff(effect,w)} 个百分点**。{conclusion}",
         f"同一组权重面对 {len(m['opponents'])} 类对手，在 {m['layouts']} 个棋阵交换红白，共 {m['game_count']} 场。"
         "干预发生在最近实际相机帧至少有两条新鲜棋子轨迹、控制器首次提交带专家的路线时。两组先执行同一个触发动作，一组随后锁定专家，另一组继续自行选择。"
         "两组都可重新规划路线、避让和搜索，金球重摆后采用相同的首球逻辑。",
         table(["分组","有效","胜","负","待称重","无效","进入金球"],[
             winrow(name(b),whole["branches"][b]) for b in m["branches"]]),
         table(["对手","共同有效局","明确胜率差及 95% 区间（百分点）","折半积分率差及 95% 区间（百分点）"],[
             (name(k),r[conf]["common_valid_games"],diff(r[conf],w),diff(r[half]))
             for k,r in ((k,groups[k]) for k in [*m["opponents"],"all"])]),
         f"配对审计有 {integer(audit['paired_games'])} 对。两组都触发 {integer(audit['both_triggered'])} 对，两组均未触发 "
         f"{integer(audit['neither_triggered'])} 对，至少一组触发 {integer(audit['at_least_one_triggered'])} 对。"
         f"触发时刻、首位专家、初始动作及新鲜棋子数同时相同 {integer(audit['both_same_tick_expert_action_count'])} 对。"
         f"两组观测位姿的最大单轴差为 {audit['max_pose_delta_tenth_mm_axis']/10:g} mm。",
         table(["分组","满足触发场数","触发后换过专家的场数","触发后专家切换次数","触发后路线提交","普通动作类别变化","违反专家锁定的局"],[
            (name(b),*(integer(v[k]) for k in ("eligible","changed_expert_after_trigger","expert_switches_after_trigger",
               "commits_after_trigger","action_switches","frozen_expert_violations")))
            for b,v in ((m["branches"][0],dyn),(m["branches"][1],locked))]),
         f"在共同有效的换边对中，继续切换把 {integer(audit['wins_gained_by_dynamic'])} 个原未赢场次变为明确胜局，"
         f"并失去 {integer(audit['wins_lost_by_dynamic'])} 个原已赢场次。未触发的场次也保留在预先约定的比较中。"]
    if "elapsed_this_invocation_seconds" in summary:
        out.append("本次仿真任务调用耗时 "+time_line(summary["elapsed_this_invocation_seconds"])+"。")
    out.append(link(root,folder/"summary.json","锁定干预的 GPU 汇总")+" · "+link(root,folder/"manifest.json","触发定义与实验设计"))
    return out


def counter_section(root):
    folder=root/"counterplay"
    m=load(folder/"manifest.json")
    summary=load(folder/"matches"/"summary.json")
    paired=load(folder/"comparisons.json")
    master=load(root/"manifest.json")
    fields=master["totals_columns"]
    results=[dict(zip(fields,row,strict=True)) for row in summary["totals"]]
    profiles=m["profiles"]
    mapping=m["mapping"]
    # Counts here describe the schedule declared by the manifest, before play.
    games_per_profile=2*m["layouts"]*len(m["opponents"])
    if len(profiles)!=len(results) or any(r["scheduled"]!=games_per_profile for r in results):
        raise ValueError("动态对手档案的赛程与终局汇总不一致")
    roles=[[name(role) for role,j in zip(m["labels"],mapping,strict=True) if j==i] for i in range(len(profiles))]
    out=["## 对手也会中途改变打法",
         f"{m['layouts']} 个新棋阵，{len(m['opponents'])} 种动态对手，每个不同配置计划 {games_per_profile} 场。"
         f"{len(m['labels'])} 个角色按模板名称及完整权重去重后实际参赛 {len(profiles)} 个配置，对应 {len(profiles)*games_per_profile} 场。"
         "相同配置若占两个角色，二者引用同一批结果。",
         table(["冻结角色","控制器","有效","胜","负","待称重","无效","进入金球","有效局积分率"],[
              ([ "、".join(roles[i]),profile[0]]+winrow("",results[i])[1:]+[rate(results[i]["points_per_valid"])])
              for i,profile in enumerate(profiles)]),
         table(["六类动态对手",*["、".join(r)+" 胜/负/待称重" for r in roles]],[
             [name(op)]+[format_wlp(master["outcome_statistics"],summary["statistics"][p][k]) for p in range(len(profiles))]
             for k,op in enumerate(m["opponents"])]),
         table(["同一对手及棋阵下的比较","共同有效局","积分率差及 95% 区间（百分点）"],[
             (name(a)+"减"+name(b),r["common_valid_games"],diff(r)) for a,b,r in pairs(paired)])]
    if len(profiles)<len(m["labels"]):
        out.append("同一份配置与自身的配对差按定义为零，它只标识重复角色。")
    if "stage_wall_seconds" in summary:
        out.append("本次动态对手阶段调用耗时 "+time_line(summary["stage_wall_seconds"])+"。")
    out.append(link(root,folder/"matches"/"summary.json","六类对手的 GPU 汇总")+" · "+link(root,folder/"comparisons.json","配对区间"))
    return out


def format_wlp(fields,row):
    r=dict(zip(fields,row,strict=True))
    return " / ".join(integer(r[k]) for k in ("wins","losses","pending_mass"))


def pairs(data):
    for key,result in data.items():
        a,b=key.split("_minus_")
        yield a,b,result


def gate_section(root,folder):
    d=load(folder/"result.json")
    m=load(folder/"manifest.json")
    arms=d["blind_arms"]
    summary=[dict(zip(d["total_fields"],row,strict=True)) for row in d["totals"]]
    games=d["requested_games"]
    p=d["paired_points_differences"]
    updated=p["initial_gate"]["all"]
    usage=d["regulation_and_gold_usage"]
    out=["## 从比赛胜负学习何时调用六个专家",
         f"ES 更新后的门控减同结构初始门控，盲测积分率差为 **{diff(updated)} 个百分点**。"
         +implication(updated,"points_rate_difference","本组棋阵支持使用更新后的门控。","本组棋阵支持保留初始门控。"),
         f"该实验的 432 场包含训练 {games['train']} 场、选型 {games['selection']} 场、独立盲测 {games['blind']} 场。"
         f"对称扰动进化策略使用成对比赛回报更新六位专家的门控系数，选型冻结第 {d['selected_generation']} 代。"
         "门控依据局部赛况，在提交新路线时选择专家。训练前、训练后的门控共享专家实现，金球统一争首球。",
         table(["盲测组","有效","胜","负","待称重","无效","进入金球","有效局积分率","常规移动路线专家切换","金球移动路线专家切换"],[
             winrow(name(a),summary[i])+[rate(summary[i]["valid_points_rate"]),integer(usage[i][0][42]),integer(usage[i][1][42])]
             for i,a in enumerate(arms)]),
         table(["更新门控减参照组","对手池","共同有效局","积分率差及 95% 区间（百分点）"],[
             (name(key),name(group),r["common_valid_games"],diff(r)) for key,groups in p.items() for group,r in groups.items()]),
         f"这项盲测的对手为 {'、'.join(name(x) for x in d['opponents'])}。在 ES 内部对照中，固定参照是预设的清门策略。"
         "门控与初始门控的比较才直接检验此次系数更新。"]
    clocks=[]
    for stage in [*(f"train_{g}" for g in range(1,m["training"]["generations"]+1)),"selection","blind"]:
        file=folder/stage/"summary.json"
        if file.is_file():
            rec=load(file)
            if "wall_seconds" in rec:
                title=("训练第 "+stage.split("_")[-1]+" 代") if stage.startswith("train") else {"selection":"选型","blind":"盲测"}[stage]
                clocks.append((title,time_line(rec["wall_seconds"])))
    if clocks:
        out.append(table(["ES 仿真阶段","本次调用耗时"],clocks))
    out.extend([link(root,folder/"result.json","门控盲测的 GPU 汇总")+" · "+link(root,folder/"frozen_gate.json","冻结门控系数")])
    return out


def duel_section(root,path):
    d=load(path)
    totals=d["totals"]
    cis=d["intervals"]
    caveat=""
    if any(totals[a]["reference_error"] for a in ("CEM","ES")):
        caveat="直接交锋触发了控制器一致性错误，胜负不能用于部署选择。"
    else:
        ref=cis["ES"]
        bounds=ref["layout_percentile_95"]
        if bounds is None:
            caveat="共同有效的换边棋阵不足。"
        elif bounds[0]>.5:
            caveat="本组棋阵上，ES 门控的配对积分率区间高于五成。"
        elif bounds[1]<.5:
            caveat="本组棋阵上，CEM 控制器占优，ES 门控的配对积分率区间低于五成。"
        else:
            caveat="ES 门控的配对积分率区间覆盖五成，直接交锋尚不足以判出稳定优势。"
    def interval(record):
        ci=record["layout_percentile_95"]
        return "无共同有效样本" if ci is None else f"{rate(record['paired_points'])} [{rate(ci[0])}, {rate(ci[1])}]"
    return ["## ES 门控直接迎战 CEM 部署配置",
        f"CEM 部署控制器 **{d['cem_style']}** 对第 {d['es_selected_generation']} 代 ES 门控，共 {2*d['layouts']} 场。"
        f"首个棋阵种子 {d['first_seed']}，共 {d['layouts']} 个棋阵，双方交换红白。{caveat}",
        table(["参赛方","有效","胜","负","待称重","无效","进入金球","完整换边局","自身配对积分率及 95% 区间","一致性错误位"],[
            winrow(a,totals[a])+[cis[a]["paired_valid_games"],interval(cis[a]),totals[a]["reference_error"]] for a in ("CEM","ES")]),
        "两行记录同一批交锋。各自积分率区间基于完整换边棋阵。",
        link(root,path,"直接交锋结果与 GPU 区间")]


def dwell_section(root,path):
    d=load(path)
    groups=d["groups"]
    audit=d["audit"]
    effect=groups["all"]["dwell_minus_original"]
    names={"original":"原切换逻辑","dwell_3s":"保持专家至少 3 秒"}
    arms=groups["all"]["branches"]
    if d["audit_passed"]:
        reason=implication(effect,"points_rate_difference","本组棋阵支持启用 3 秒保持。",
                           "本组棋阵支持原切换逻辑。")
    else:
        reason="基线一致性或保持时长检查未通过，这组差异不能用于部署决策。"
    def duration(ticks):
        return "无可计算切换" if ticks<0 else f"{ticks*.005:.3f} 秒"
    return ["## 末段是否需要抑制来回切换",
        f"对 **{d['model']}**，保持专家至少 3 秒减原切换逻辑的积分率差为 **{diff(effect)} 个百分点**。{reason}",
        "两组在 12 个新棋阵对 4 类对手交换红白，共 192 场。常规赛首次提交移动指令或更换移动专家时开始计时。"
        "保持期间仍可重新规划同一专家的路线和紧急避让。同一专家重规划不会重设计时，金球使用原策略。",
        table(["分组","有效","胜","负","待称重","无效","进入金球"],[
            winrow(label,arms[key]) for key,label in names.items()]),
        table(["分组","全局移动专家切换","发生移动专家切换的局","最小切换间隔","少于 3 秒的切换","末段移动专家切换",
               "末段清门 ↔ 探门","末段受抑制的换专家请求"],[
            (label,integer(v["moving_expert_changes"]),integer(v["games_with_moving_expert_change"]),
             duration(v["minimum_change_interval_ticks_or_minus_one"]),integer(v["sub_3s_changes"]),
             integer(v["closing_expert_changes"]),integer(v["closing_clear_scout_alternations"]),integer(v["closing_suppressions"]))
            for key,label in names.items() for v in [arms[key]]]),
        "末段为常规赛第 106–120 秒。清门 ↔ 探门按连续两次已下发的移动指令统计，后一次在末段且两类动作发生互换便记一次。"
        "专家切换记录更换上层专家，动作往返记录棋车实际接到的移动指令。这些行为计数覆盖全部预定常规赛。",
        table(["对手","共同有效局","3 秒保持减原逻辑的积分率差与 95% 区间（百分点）"],[
            (name(k),v["dwell_minus_original"]["common_valid_games"],diff(v["dwell_minus_original"]))
            for k,v in groups.items()]),
        f"基线逐车逐控制拍与原控制器核对，实际 {integer(audit['baseline_observed_side_ticks'])} 拍，"
        f"预期 {integer(audit['baseline_expected_side_ticks'])} 拍。动作、专家、路线、阶段、提交数或速度指令不一致 "
        f"{integer(audit['baseline_mismatches'])} 拍。3 秒组间隔违规 {integer(audit['dwell_interval_violations'])} 次。",
        link(root,path,"3 秒保持试验的 GPU 结果与审计")]


def generate(run,gate,duel,partial):
    req=[("首位专家锁定试验", [run/"switch_trial"/s for s in ("manifest.json","summary.json")], lambda:freeze_section(run)),
         ("六类动态对手", [run/"manifest.json",run/"counterplay"/"manifest.json",run/"counterplay"/"matches"/"summary.json",
                       run/"counterplay"/"comparisons.json"], lambda:counter_section(run)),
         ("ES 门控三组对照",[gate/"manifest.json",gate/"result.json"],lambda:gate_section(run,gate))]
    missing=[p for _,files,_ in req for p in files if not p.is_file()]
    if missing and not partial:
        raise FileNotFoundError("完整报告等待归档文件："+", ".join(str(p) for p in missing))
    out=["# 临场换打法对照"+("（部分实验已归档）" if missing else ""),
         "要判断途中换打法有没有收益，先看同一模型的专家锁定试验。要决定 ES 门控能否替换 CEM 部署配置，看两者在相同棋阵的直接交锋。"
         "另外两项分别回答遇到会变招的对手时表现怎样，以及门控系数经过训练后是否优于初值。"]
    for title,files,render in req:
        if all(p.is_file() for p in files):
            out.extend(render())
        else:
            out.extend(["## "+title,"该项完整汇总尚未归档。"])
    if duel.is_file():
        out.extend(duel_section(run,duel))
    else:
        out.extend(["## ES 门控直接迎战 CEM 部署配置",
                    "48 场直接交锋的 GPU 汇总尚未归档，两者的相对强弱暂时无法由此判断。"])
    dwell=run/"dwell_trial"/"summary.json"
    if dwell.is_file():
        out.extend(dwell_section(run,dwell))
    else:
        out.extend(["## 末段是否需要抑制来回切换","3 秒保持试验的 GPU 汇总尚未归档。"])
    out.extend(["## 如何使用这组证据",
        "各项实验使用独立棋阵、不同对手和不同干预，表内的配对区间才对应同场比较。"
        "明确胜率中，待称重记作未获得明确胜场。积分率按胜 1、待称重 0.5、负 0 记，诊断无效场单列。"
        "区间按棋阵成组重抽样，保留该棋阵的红白换边。模拟器中的固定摩擦、观测噪声和棋子接触仍需实车标定。",
        "文中的耗时来自电脑上相应批量仿真任务的单次调用。读取既有检查点会影响耗时。车载控制周期、相机到电机的延迟及实车胜率需要在目标硬件上测量。"])
    return "\n\n".join(out)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path(__file__).with_name("results")/"device_campaign")
    p.add_argument("--gate",type=Path,help="ES run folder, default <results>/learned_gate")
    p.add_argument("--duel",type=Path,help="Optional GPU duel summary, default <results>/gate_duel.json")
    p.add_argument("--partial",action="store_true",help="Render completed sections and explicitly mark outstanding experiments")
    args=p.parse_args()
    try:
        content=generate(args.run,args.gate or args.run.parent/"learned_gate",
                         args.duel or args.run.parent/"gate_duel.json",args.partial)
    except (FileNotFoundError,KeyError,ValueError) as e:
        p.exit(2,f"{e}\n")
    args.run.mkdir(parents=True,exist_ok=True)
    path=args.run/"临场换打法对照.md"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(content,encoding="utf8")
    tmp.replace(path)
    print(path.resolve())


if __name__=="__main__":
    main()
