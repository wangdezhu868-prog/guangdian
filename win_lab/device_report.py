"""Render the frozen CUDA campaign from its stage summaries and terminal records.

This reader never constructs a simulator or controller. It uploads completed
blind batches for paired bootstrap intervals and diagnostics on CUDA. Python
checks schemas, copies results and renders the Chinese Markdown and JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

from win_lab import device_search as search


ROLES = ("best_adaptive","best_fixed","neutral_adaptive")
ROLE_ZH = ("最佳自适应","最佳固定","中性自适应")
GROUP_ZH = {"all":"全部对手","seen_opponents":"训练见过的对手","new_opponents":"留出对手"}
KNOWN = {"direct":"直接抢分","poach":"清对方已得分棋","intercept":"中场截棋","sweep":"持续扫边",
         "scatter":"先打散","stage":"边路留身位","guard":"护门","raid":"探空门"}
ACTIONS_ZH = ("送入己门","对准通道","清对方门","截棋","推边冻结","打散",
              "边路留位","护门","探门","搜索","避让","驻车")
DIAG_FIELDS = ("valid_games","games_with_expert_switch","valid_expert_switches","valid_action_changes",
               "valid_action_commits","valid_reg_resets","valid_gold_resets","invalid_games",
               "bad_layout","bad_command","bad_state","contact_or_solver_capacity","unsettled",
               "unresolved_after_gold","valid_gold_entries","candidate_tactical_commits",
               "candidate_observation_yield_hold_commits")


@wp.kernel(enable_backward=False)
def _columns(a:wp.array2d(dtype=float), ret:wp.array(dtype=float)):
    k=wp.tid()
    total=float(0)
    for i in range(a.shape[0]):
        total+=a[i,k]
    ret[k]=total


@wp.kernel(enable_backward=False)
def _rates(groups:wp.array3d(dtype=float), result:wp.array3d(dtype=float)):
    c,o=wp.tid()
    n=groups[c,o,1]
    for j in range(10):
        result[c,o,j]=groups[c,o,j]
    result[c,o,10]=wp.where(n>0.0,groups[c,o,2]/wp.max(1.0,n),-1.0)
    result[c,o,11]=wp.where(n>0.0,groups[c,o,6]/wp.max(1.0,n),-1.0)


@wp.kernel(enable_backward=False)
def _opponent_groups(groups:wp.array3d(dtype=float), split:int, result:wp.array3d(dtype=float)):
    c,group,k=wp.tid()
    first=wp.where(group==0,0,split)
    last=wp.where(group==0,split,groups.shape[1])
    total=float(0)
    for o in range(first,last):
        total+=groups[c,o,k]
    result[c,group,k]=total


@wp.kernel(enable_backward=False)
def _diagnose(rows:wp.array2d(dtype=int), per:int, ret:wp.array2d(dtype=int)):
    c=wp.tid()
    for j in range(per):
        i=c*per+j
        if rows[i,0]!=0:
            ret[c,0]+=1
            ret[c,1]+=int(rows[i,40]>0)
            ret[c,2]+=rows[i,40]
            ret[c,3]+=rows[i,12]
            ret[c,4]+=rows[i,14]
            ret[c,5]+=rows[i,8]
            ret[c,6]+=rows[i,9]
            ret[c,13]+=int(rows[i,1]<0)
            ret[c,14]+=rows[i,4]
            for a in range(12):
                if a<8:
                    ret[c,15]+=rows[i,16+a]
                else:
                    ret[c,16]+=rows[i,16+a]
        else:
            ret[c,7]+=1
            bits=rows[i,6] | rows[i,7]
            for bit in range(5):
                ret[c,8+bit]+=int((bits & (1 << bit))!=0)


@wp.kernel(enable_backward=False)
def _family_summary(ids:wp.array(dtype=int), weights:wp.array2d(dtype=float), stats:wp.array2d(dtype=float),
                    actions:wp.array2d(dtype=int), target:wp.array(dtype=int), ret:wp.array2d(dtype=int)):
    f=wp.tid()
    for i in range(ids.shape[0]):
        if ids[i]==target[f]:
            ret[f,0]+=1
            unique=bool(True)
            for j in range(i):
                if ids[j]==ids[i]:
                    same=bool(True)
                    for k in range(12):
                        if weights[j,k]!=weights[i,k]:
                            same=False
                    if same:
                        unique=False
            ret[f,1]+=int(unique)
            ret[f,2]+=int(stats[i,0])
            ret[f,3]+=int(stats[i,1])
            ret[f,4]+=actions[i,0]
            ret[f,5]+=actions[i,28]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def raw_blind(root, manifest, n):
    width=len(manifest["terminal_columns"])
    expected=search.BASE_COLS+tuple("candidate_"+s for s in manifest["actions"])+tuple(
        "opponent_"+s for s in manifest["actions"])+search.EXPERT_COLS
    if tuple(manifest["terminal_columns"])!=expected:
        raise ValueError("盲测终局字段与报告统计内核不匹配")
    rows=search.empty((n,width),int)
    batch=manifest["batch"]
    for start in range(0,n,batch):
        count=min(n-start,batch)
        path=root/"blind"/f"jobs_{start:06}_{count}.npy"
        chunk=np.load(path,allow_pickle=False)
        if chunk.shape!=(count,width) or chunk.dtype!=np.int32:
            raise ValueError(f"终局块的形状或数据类型不匹配 {path}")
        # The host transfers the bytes. All reductions on match outcomes run on CUDA.
        wp.copy(rows.flatten(),search.arr(chunk).flatten(),dest_offset=start*width,count=count*width)
    return rows


def device_sum(table, n):
    a=search.arr(table,float)
    ret=search.empty(n)
    search.launch(_columns,n,[a,ret])
    return ret.numpy().tolist()


def enrich_rates(data):
    n,m,_=data.shape
    result=search.empty((n,m,12))
    search.launch(_rates,(n,m),[data,result])
    return result.numpy().tolist()


def check_files(root, manifest):
    d=manifest["design"]
    stages=[f"train_{i:02}" for i in range(d["generations"])]+["selection","blind"]
    paths=[root/stage/"summary.json" for stage in stages]
    paths.extend(root/f for f in ("deployment.json","best_adaptive.json","blind_comparisons.json"))
    if manifest["preset"]=="full":
        paths.append(root/"best_switch.json")
    missing=[str(p.relative_to(root)) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("正式赛程尚未全部归档，等待 "+ "、".join(missing))
    return stages


def collect(root):
    m=read(root/"manifest.json")
    stages=check_files(root,m)
    d=m["design"]
    if tuple(m["outcome_statistics"])!=search.STAT_COLS or tuple(m["terminal_columns"][-2:])!=search.EXPERT_COLS:
        raise ValueError("归档字段不匹配")
    if hashlib.sha256(Path(search.__file__).read_bytes()).hexdigest()!=m["source_sha256"]["device_search.py"]:
        raise ValueError("当前复算区间的程序版本与赛前冻结版本不同")
    deploy=read(root/"deployment.json")
    comparison=read(root/"blind_comparisons.json")
    if (not deploy["selected_before_blind"] or deploy["source_sha256"]!=m["source_sha256"]
            or deploy["selection"]!=comparison["preselected"]):
        raise ValueError("冻结配置与正式盲测档案不一致")
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("补充分对手区间与终局诊断需要 CUDA")
    totals=[]
    tables={}
    train_ids, train_weights, train_totals, train_actions=[],[],[],[]
    for name in stages:
        tab=read(root/name/"summary.json")
        tables[name]=tab
        stage="train" if name.startswith("train_") else name
        if tab["first_seed"]!=m["seeds"][stage] or tab["layouts"]!=d[stage+"_layouts"]:
            raise ValueError(f"{name} 棋阵范围不匹配")
        totals.append(device_sum(tab["totals"],10))
        if stage=="train":
            if len(tab["candidate_ids"])!=d["pop"]:
                raise ValueError("训练代的候选数量不完整")
            train_ids.extend(tab["candidate_ids"])
            train_weights.extend(tab["normalized_weights"])
            train_totals.extend(tab["totals"])
            train_actions.extend(tab["regulation_action_totals"])
    families=m["families"]
    fam=wp.zeros((len(families),6),dtype=int,device=search.DEVICE)
    args=[search.arr(train_ids),search.arr(train_weights,float),search.arr(train_totals,float),
          search.arr(train_actions),search.arr([m["controller_names"].index(f) for f in families]),fam]
    search.launch(_family_summary,len(families),args)
    select=tables["selection"]
    blind=tables["blind"]
    finalists=deploy["all_finalists"]
    if ([f["label"] for f in finalists]!=list(ROLES) or [f["weights"] for f in finalists]!=blind["normalized_weights"]
            or [f["policy_name"] for f in finalists]!=[m["controller_names"][i] for i in blind["candidate_ids"]]):
        raise ValueError("盲测候选与赛前冻结的三行不一致")
    opp=[m["controller_names"][i] for i in blind["opponent_ids"]]
    if opp!=m["training_opponents"]+m["opponents_new_in_blind"]:
        raise ValueError("盲测对手顺序不完整")
    nc,no,nl=len(finalists),len(opp),blind["layouts"]
    seen=len(m["training_opponents"])
    raw=raw_blind(root,m,nc*no*nl*2)
    # Independent terminal re-aggregation uses the frozen official CUDA counting kernels.
    st,_,_,_=search.stats_for(raw,nc,no,nl)
    if st.numpy().tolist()!=blind["statistics"]:
        raise ValueError("终局块与盲测汇总不一致")
    diag=wp.zeros((nc,len(DIAG_FIELDS)),dtype=int,device=search.DEVICE)
    search.launch(_diagnose,nc,[raw,no*nl*2,diag])
    groups=search.empty((nc,2,10))
    search.launch(_opponent_groups,(nc,2,10),[st,seen,groups])
    by_opponent={}
    for a,b in ((0,1),(0,2),(1,2)):
        key=f"{ROLES[a]}_minus_{ROLES[b]}"
        by_opponent[key]={op:search.interval(raw,nl,no,j,j+1,a,b) for j,op in enumerate(opp)}
    best_switch=read(root/"best_switch.json") if m["preset"]=="full" else None
    schemas={"counts":m["outcome_statistics"],"rates":m["outcome_statistics"]+["strict_win_rate","points_rate"],
             "families":["parameter_slots","unique_vectors_within_family","scheduled","valid","action_changes","expert_switches"],
             "actions":m["action_totals_columns"]}
    return dict(manifest=m,schemas=schemas,deploy=deploy,best_switch=best_switch,
                stage_totals=dict(zip(stages,totals)),overall=device_sum(totals,10),
                family_counts=dict(zip(families,fam.numpy().tolist())),
                selection={k:select[k] for k in ("candidate_ids","normalized_weights","totals","regulation_action_totals","selection_objective","ranks")},
                blind={k:blind[k] for k in ("totals","regulation_action_totals","selection_objective")},
                opponents=opp,rates_by_opponent=enrich_rates(st),rates_by_pool=enrich_rates(groups),
                overall_blind_rates=[v[0] for v in enrich_rates(search.arr([[t[:10]] for t in blind["totals"]],float))],
                audits=[dict(zip(DIAG_FIELDS,row)) for row in diag.numpy().tolist()],
                paired=comparison["paired"],paired_by_opponent=by_opponent)


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]+
                    ["| "+" | ".join(str(c) for c in row)+" |" for row in rows])


def pct(v):
    return "—" if v is None or v<0 else f"{100*v:.1f}%"


def difference(record):
    est=record["points_rate_difference"]
    ci=record["layout_bootstrap_95"]
    if est is None or ci is None:
        return "无共同有效样本"
    return f"{100*est:+.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]"


def integer(x):
    return f"{int(x):,}"


def report(data):
    m=data["manifest"]
    d=m["design"]
    dep=data["deploy"]
    candidates=dep["all_finalists"]
    select=data["selection"]
    idx=ROLES.index(dep["selection"])
    all_counts=data["overall"]
    totals=data["blind"]["totals"]
    audits=data["audits"]
    per=data["rates_by_opponent"]
    pairs=data["paired"]
    versus="best_adaptive_minus_best_fixed"
    effect=pairs[versus]["all"]
    ci=effect["layout_bootstrap_95"]
    if ci is None:
        evidence="有效的共同棋阵不足以估计自适应相对固定的优势。"
    elif ci[0]>0:
        evidence="这组盲测中，最佳自适应相对最佳固定的配对区间完全高于零。"
    elif ci[1]<0:
        evidence="这组盲测中，最佳固定相对最佳自适应的配对区间完全高于零。"
    else:
        evidence="配对区间包含零，这组盲测仍容许最佳自适应和最佳固定各自占优。"
    legs=[f"**{candidates[idx]['policy_name']}** 在独立选型棋阵赢得部署资格。盲测中该配置取得 "
          f"**{integer(totals[idx][2])} 胜、{integer(totals[idx][3])} 负**，另有 {integer(totals[idx][4])} 局待称重，"
          f"{integer(totals[idx][5])} 局无效。有效局竞赛积分率为 **{pct(totals[idx][10])}**。",
          f"最佳自适应减最佳固定的积分率差为 **{difference(effect)} 个百分点**，方括号为按开局棋阵重抽样的 95% 区间。{evidence}"]
    text=["# GPU 四面推棋策略盲测报告",*legs,"## 比赛与有效性",
          f"{m['gpu']} 上由 MuJoCo Warp 计算接触。两台 300 mm 方车固定朝向，用四面挡板平移推整片。每组对手和棋阵都交换红白。"
          f"常规赛 120 秒，平分后重新布棋进入 60 秒金球。终局仍待称重的有效局在积分率中取 0.5，明确胜局取 1，负局取 0。无效局单列。",
          table(["阶段","计划局","有效局","胜","负","待称重","无效","有效局进金球"],[
               (("训练第 "+str(int(k[-2:])+1)+" 代" if k.startswith("train") else {"selection":"选型","blind":"盲测"}[k]),
                *(integer(v[j]) for j in (0,1,2,3,4,5,9))) for k,v in data["stage_totals"].items()]+
               [("合计",*(integer(all_counts[j]) for j in (0,1,2,3,4,5,9)))]),
          f"训练使用 {d['pop']} 组 × {d['generations']} 代，共 {d['pop']*d['generations']} 个参数槽，"
          f"覆盖 {len(m['families'])} 个动态模板。训练、选型、盲测分别使用 {d['train_layouts']}、{d['selection_layouts']}、{d['blind_layouts']} 个棋阵，"
          f"首个种子依次为 {m['seeds']['train']}、{m['seeds']['selection']}、{m['seeds']['blind']}。每代训练使用同一批训练棋阵。",
          "## 盲测三组打法",
          table(["冻结角色","控制器","有效局","胜 / 负 / 待称重","明确胜局率","选型积分率","盲测见过对手积分率","盲测留出对手积分率","盲测全部积分率"],[
             (ROLE_ZH[i],c["policy_name"],integer(totals[i][1])," / ".join(integer(totals[i][j]) for j in (2,3,4)),
              pct(data["overall_blind_rates"][i][10]),pct(select["totals"][dep["selection_rows"][i]][10]),
              pct(data["rates_by_pool"][i][0][11]),pct(data["rates_by_pool"][i][1][11]),pct(totals[i][10]))
             for i,c in enumerate(candidates)]),
          "每个角色使用相同的对手、棋阵和换边安排。下面的差异只采用双方均通过诊断的完整换边对，同一棋阵的两种颜色和多个对手共同抽样。"
          "“共同有效局”按每个候选参与比较的对局数记。",
          table(["左侧减右侧","对手池","共同有效局","积分率差与 95% 区间（百分点）"],[
             (f"{ROLE_ZH[a]}减{ROLE_ZH[b]}",GROUP_ZH[k],integer(v["common_valid_games"]),difference(v))
             for a,b in ((0,1),(0,2),(1,2)) for k,v in pairs[f"{ROLES[a]}_minus_{ROLES[b]}"].items()]),
          "## 在不同对手面前的表现",
          table(["对手","最佳自适应积分率","最佳固定积分率","中性自适应积分率","共同有效局","自适应减固定（百分点）"],[
             (KNOWN.get(op,op),pct(per[0][i][11]),pct(per[1][i][11]),pct(per[2][i][11]),
              integer(data["paired_by_opponent"][versus][op]["common_valid_games"]),
              difference(data["paired_by_opponent"][versus][op])) for i,op in enumerate(data["opponents"])]),
          "分对手的 95% 区间描述各自的配对样本，同时比较多个对手会增加偶然发现。其余两组角色对比的分对手区间保存在同目录 JSON 中。",
          "## 车在比赛中实际切换了什么",
          "下表仅统计盲测有效常规赛。动作类别变化可能来自搜索、绕行后的避让或驻车。专家切换单独计数，表示显式组合控制器在重新承诺路线时真正更换了调用的策略。",
          table(["角色","有效局","提交动作","棋/门操作提交¹","探门/搜索/避让/驻车提交","动作类别变化","发生专家切换的局","专家切换次数"],[
             (ROLE_ZH[i],*(integer(a[k]) for k in ("valid_games","valid_action_commits","candidate_tactical_commits",
             "candidate_observation_yield_hold_commits","valid_action_changes","games_with_expert_switch","valid_expert_switches")))
             for i,a in enumerate(audits)]),
          "¹ 棋/门操作合计送入己门、对准通道、清对方门、截棋、推边冻结、打散、边路留位和护门。连续轨迹、金球期的动作序列及每次切换的因果收益没有进入这批终局文件。",
          "## 选型及搜索覆盖",
          "选型时的目标为四类训练对手平均积分率的 75% 加最难对手积分率的 25%。仅完整有效的换边对贡献目标分，分母固定为计划赛程。"
          "下表的排名和目标值直接取自 GPU 选型结果。"]
    select_rows=dep["selection_rows"]
    indices=list(range(len(m["fixed_selection_candidates"])))+select_rows
    bs=data["best_switch"]
    if bs:
        indices.append(bs["selection_row"])
    inds=list(dict.fromkeys(indices))
    text.append(table(["选型行","模板","预冻结角色","排名","选型目标","选型有效局","动作类别变化²","专家切换²"],[
        (i,m["controller_names"][select["candidate_ids"][i]],"、".join(
         [ROLE_ZH[j] for j,sel in enumerate(select_rows) if i==sel]+(["最佳显式组合"] if bs and i==bs["selection_row"] else [])) or "固定候选",
         select["ranks"][i]+1,pct(select["selection_objective"][i]),integer(select["totals"][i][1]),
         integer(select["regulation_action_totals"][i][0]),integer(select["regulation_action_totals"][i][28])) for i in inds]))
    text.append("² 选型和训练归档的动作计数覆盖全部计划常规赛，其中包含诊断未通过的场次。盲测动作表已按终局有效性重新过滤。")
    text.append("固定候选在选型中的实际操作分项如下。各列统计承诺次数，同一场可以多次操作。")
    text.append(table(["固定打法",*ACTIONS_ZH],[
        (KNOWN.get(name,name),*(integer(v) for v in select["regulation_action_totals"][i][4:16]))
        for i,name in enumerate(m["fixed_selection_candidates"])]))
    if bs:
        status="与盲测三组中的一组相同，已进入盲测。" if bs["evaluated_in_blind"] else "仅参加训练和选型，本次盲测没有单独评估该配置。"
        text.append(f"最佳显式专家组合为 **{bs['policy_name']}**，选型行 {bs['selection_row']}。{status}")
    text.extend([table(["训练模板","参数槽","不同权重向量","计划局","有效局","动作类别变化²","专家切换²"],[
           (name,*(integer(x) for x in values)) for name,values in data["family_counts"].items()]),
         "## 无效场与适用范围",
         table(["盲测角色","无效","布棋失败","命令非有限","物理状态非有限","接触容量或解算异常","终场未稳","有效局中的僵持复位（常规 / 金球）"],[
             (ROLE_ZH[i],*(integer(a[k]) for k in ("invalid_games","bad_layout","bad_command","bad_state",
               "contact_or_solver_capacity","unsettled")),f"{integer(a['valid_reg_resets'])} / {integer(a['valid_gold_resets'])}")
             for i,a in enumerate(audits)]),
         f"一个无效场可触发多个诊断条件。赛前固定的三组配置只在 {d['blind_layouts']} 个新棋阵上独立比较，同一棋阵下的多场比赛具有相关性。"
         f"训练搜索 {d['pop']*d['generations']} 个参数槽，训练棋阵只有 {d['train_layouts']} 个，选择数据上的领先可能来自重复使用棋阵。"
         "留出对手指训练及选型时没有以对手身份出现的四类固定控制器，其模板也曾参与固定候选选型。实车挡板摩擦、麦轮侧滑、棋堆接触和视觉遮挡仍需实测标定。"
         "竞赛积分率中的待称重值是实验口径，实际名次取决于赛事称重。",
         "选型结束即冻结部署文件。硬件执行时按文件内的特征顺序加载全部 12 维权重。",
         "[总体部署配置](deployment.json) · [最佳自适应配置](best_adaptive.json)"
            +(" · [最佳显式组合](best_switch.json)" if bs else "")
            +" · [赛前参数和源码版本](manifest.json) · [完整盲测统计](device_report.json)",
         "交叉熵搜索在每个动态模板内部独立采样并用优秀个体更新均值和方差。"
         "公开实现提供了带边界的高斯采样、精英筛选和动量更新。"
         f" [mbrl-lib 的 CEMOptimizer]({m['cem_reference']})"])
    return "\n\n".join(text)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("win_lab/results/device_campaign"))
    args=parser.parse_args()
    if not (args.run/"manifest.json").is_file():
        parser.exit(2,"找不到该对抗实验的 manifest.json\n")
    try:
        data=collect(args.run)
    except FileNotFoundError as e:
        parser.exit(2,f"{e}\n")
    md=report(data)
    search.atomic_json(args.run/"device_report.json",data)
    target=args.run/"GPU策略盲测报告.md"
    temp=target.with_suffix(".tmp")
    temp.write_text(md,encoding="utf8")
    temp.replace(target)
    print(target.resolve())


if __name__=="__main__":
    main()
