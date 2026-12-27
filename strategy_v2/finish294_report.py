"""Board-paired diagnostics. All rows are held layout predictions or actual fixed arms."""
from pathlib import Path
import numpy as np

from strategy_v2.finish294 import read,sha,OUT,CONTROLLERS
from strategy_v2.pulse_data import save


class Intervals:
    """Resample all observations from a layout together, separately within each domain."""
    def __init__(self,d):
        domains = d["domain"]
        board = d["board"]
        self.map = np.zeros(len(board),int)
        weights = []
        offset = 0
        rng = np.random.default_rng(29491)
        for v in np.unique(domains):
            take = domains==v
            bids,pos = np.unique(board[take],return_inverse=True)
            self.map[take] = offset+pos
            n = len(bids)
            offset += n
            sample = rng.integers(n,size=(16384,n))
            counts = np.zeros((len(sample),n))
            np.add.at(counts,(np.arange(len(sample))[:,None],sample),1.)
            weights.append(counts)
        self.mat = np.concatenate(weights,axis=1)

    def paired(self,delta,mask=None):
        if mask is None:
            mask = np.ones(len(delta),bool)
        if not mask.any():
            return None
        def total(x):
            return np.bincount(self.map,weights=x,minlength=self.mat.shape[1])
        a = self.mat @ total(mask*delta)
        b = self.mat @ total(mask)
        sample = a[b>0]/b[b>0]
        return dict(estimate=float(delta[mask].mean()),count=int(mask.sum()),
             boards=int(len(np.unique(self.map[mask]))),net=float(delta[mask].sum()),
             ci95=np.percentile(sample,[2.5,97.5]).tolist())


def paired(d,a,ci):
    r = np.arange(len(a))
    def get(k):
        y = d[k]
        return y[r,a]
    def delta(k):
        return get(k).astype(float)-d[k][:,0]
    win = delta("win")
    alert = delta("alert")
    margin = delta("margin")
    gold = delta("reg_tie")*d["gold"]
    np.testing.assert_array_equal(win,delta("reg_win")+gold)
    seq = get("early")
    entries = (seq!=0).any(1)
    first = np.where(entries,np.argmax(seq!=0,axis=1),-1)
    output = dict(n=len(a),won=int(get("win").sum()),unresolved=int(get("tie").sum()),
       rate=float(get("win").mean()),alerts=int(get("alert").sum()),
       win=ci.paired(win),alarm=ci.paired(alert),plus=int((win>0).sum()),minus=int((win<0).sum()),
       added=int((alert>0).sum()),removed=int((alert<0).sum()),gold=int(gold.sum()),
       regular=int(delta("reg_win").sum()),draws=int(delta("reg_tie").sum()),
       selected=np.bincount(a,minlength=3).tolist(),early_requests=int(entries.sum()),
       time_delta=margin.mean(0).tolist(),first={},domains={})
    for label,scope in (("fixed",d["domain"]==0),("noise",d["domain"]==1)):
        output["domains"][label] = dict(n=int(scope.sum()),win=ci.paired(win,scope),
            alarm=ci.paired(alert,scope),selected=np.bincount(a[scope],minlength=3).tolist())
    for i,t in enumerate((36,60,90)):
        use = first==i
        if not use.any():
            continue
        at = margin[:,[3,5,7][i]]
        output["first"][str(t)] = dict(n=int(use.sum()),win=ci.paired(win,use),
            short=ci.paired(at,use),final=ci.paired(margin[:,-1],use),
            regular=int(delta("reg_win")[use].sum()),gold=int(gold[use].sum()),
            crossed_positive_to_loss=int((use&(at>0)&(win<0)).sum()),
            requested=np.bincount(seq[use,i],minlength=5).tolist())
    return output


def baseline(y,fold):
    result = np.zeros_like(y,dtype=float)
    for i in np.unique(fold):
        result[fold==i] = y[fold!=i].mean(0)
    return result


def scoring(d,name):
    z = d["pred_"+name]
    y = {key:d[k].astype(float) for key,k in (("win","win"),("risk","alert"))}
    out = {}
    for i,(label,u) in enumerate(y.items()):
        value = np.column_stack((z[:,4+i],z[:,4+i,None]+z[:,2*i:2*i+2]))
        if np.any((value<-.00001)|(value>1.00001)):
            raise ArithmeticError("invalid conditional rate")
        control = baseline(u,d["fold"])
        delta = u[:,1:]-u[:,:1]
        def mse(a,b):
            return float(((a-b)**2).mean())
        out[label] = dict(actual=u.mean(0).tolist(),predicted=value.mean(0).tolist(),
             brier=mse(value,u),constant=mse(control,u),delta_mse=mse(z[:,2*i:2*i+2],delta),
             constant_delta_mse=mse(baseline(delta,d["fold"]),delta))
    if name=="joint":
        p = z[:,6:].reshape(-1,2,6)*np.sqrt(3)
        y = d["response"]
        mean = baseline(y,d["fold"])
        out["turn"] = dict(actual=y[:,:,:3].mean((0,1)).tolist(),
            predicted=p[:,:,:3].mean((0,1)).tolist(),
            brier=((p-y)**2).mean((0,1))[:3].tolist(),
            constant=((mean-y)**2).mean((0,1))[:3].tolist())
    return out


def summarize(folder):
    model = read(folder/"model.json")
    if sha(folder/"oof.npz")!=model["oof"]:
        raise ValueError("OOF artifact differs")
    with np.load(folder/"oof.npz",allow_pickle=False) as f:
        d = dict(f)
    ci = Intervals(d)
    results = {k[5:]:paired(d,v,ci) for k,v in d.items() if k.startswith("pick_")}
    contrasts = {}
    for alt,base in (("joint","extra"),("extra","short"),("extra","reg"),("extra","snapshot")):
        x,y = d["pick_"+alt],d["pick_"+base]
        r = np.arange(len(x))
        contrasts[alt+"_minus_"+base] = dict(disagree=int((x!=y).sum()),
               win=ci.paired(d["win"][r,x]*1.-d["win"][r,y]),
               alarm=ci.paired(d["alert"][r,x]*1.-d["alert"][r,y]))
    report = dict(model=sha(folder/"model.json"),policies=results,contrast=contrasts,
       scoring={n:scoring(d,n) for n in ("stump","cart","extra","joint","forest","snapshot")})
    save(folder/"summary.json",report)
    return report


def percent(row):
    if row is None:
        return "—"
    lo,hi = row["ci95"]
    return f"{row['estimate']:+.2%} [{lo:+.2%}, {hi:+.2%}]"


NAMES = dict(whole="原策略",early_tree="固定早盘树",anticipate="固定首版 GRU",nested="内层选模",
   stump="单层策略树",cart="CART",extra="ExtraTrees",joint="ExtraTrees + 反应辅助",
   forest="随机森林",snapshot="仅当前帧和策略状态",reg="只学常规胜负",short="只学 9.6 秒增分")


def render(folder=OUT):
    model,summary,transfer = [read(folder/(name+".json")) for name in ("model","summary","transfer")]
    if not (transfer["model"]==summary["model"]==sha(folder/"model.json")):
        raise ValueError("inconsistent models")
    p = summary["policies"]
    order = ("whole","early_tree","anticipate","nested","stump","cart","extra","joint",
             "forest","snapshot","reg","short")
    n = p["whole"]["n"]
    choice = model["selected"]
    lines = ["# 36 秒选整场策略", "",
      f"固定和扰动各 24 个棋阵，共 {n} 个四支均能评分的外部起点。以真实整场胜负为目标，"
      "常规平局才使用同阵同色的 PPO 金棋。金棋未决不计胜，整场警报只计实际进入的加赛。"
      "在 36 秒选择一次整套控制器，60 和 90 秒仍由所选控制器根据当时观测判断。"
      "三个选项都在 102、105、111 秒调用同一套原终盘策略。", "",
      f"内层选模在外折多赢 {p['nested']['plus']} 局、少赢 {p['nested']['minus']} 局，"
      f"净胜率差 {percent(p['nested']['win'])}，警报局相对原策略 {p['nested']['alarm']['net']:+.0f}。"
      f"全部训练阵的折外选择结果为 **{NAMES[choice]}**。已有批次曾被分析，"
      "下面是回顾性评估。上线前仍需要新棋阵完整闭环检验。",
      "", "## 只在同一时刻的可见信息中选择","",
      "输入为本车 30 到 36 秒每 0.6 秒一次的 11 帧局部特征和自身控制状态。"
      "原始特征保留既有 Flow 输出与对手类型后验，推理不接收裁判分数、真实对手身份、"
      "棋阵编号、物理域、自对弈隐藏真值或后续指令。辅助学习只在训练折把第 1.2、3、6 秒"
      "相对原策略的对手指令改向、门区占用差加入监督。未发起首步时，反应目标可以为零。"
      "该消融考察新增训练目标的影响，不能据此推断对手隐含意图。", "",
      "六折按完整棋阵划分，每折固定和扰动各 4 阵。红白、对手、金棋映射及全部分支共同进出。"
      "在剩余五折内轮流留一折，选出总警报局不增加且胜局最多的方法。"
      "胜局相同优先少警报，再优先少变招。保留原策略兜底。每个学习器只接受预期胜率提高"
      "且预期警报风险不增加的替代方案。外折每行仅用一次，重复回放不计样本。"
      "95% 区间按物理域分别整阵重采样 16384 次，固定折外预测，未计重新拟合的不确定性。",
      "", "## 同局全场结果","",
      "|选择规则|原 / 树 / GRU|胜局|胜率|配对胜率差与 95% 区间|警报局|新增 / 消除|",
      "|---|---:|---:|---:|---|---:|---:|"]
    for k in order:
        a = p[k]
        counts = " / ".join(map(str,a["selected"]))
        lines.append(f"|{NAMES[k]}|{counts}|{a['won']}|{a['rate']:.2%}|{percent(a['win'])}|"
                     f"{a['alerts']}|{a['added']} / {a['removed']}|")
    lines += ["","六个外折的内部选择依次为 "+ "、".join(NAMES[v["method"]] for v in model["outer"])+"。",
        "", "## 反应辅助和目标选择","",
        "|配对比较|选择不同的局数|胜率差与 95% 区间|警报率差与 95% 区间|",
        "|---|---:|---:|---:|"]
    for k,c in summary["contrast"].items():
        alt,base = k.split("_minus_")
        lines.append(f"|{NAMES[alt]} 减 {NAMES[base]}|{c['disagree']}|{percent(c['win'])}|{percent(c['alarm'])}|")
    lines += ["", "短时对照只学 36 秒后 9.6 秒门分差改善和期间新增警报，常规对照去掉加赛。"
        "只用当前帧的对照仍能读控制器自身记忆。三者与 ExtraTrees 的基本参数一致。"
        "所有对照都以最终全场胜负评分。", "",
        "|估计器|胜率 Brier / 折内常数|警报 Brier / 折内常数|胜率增量 MSE / 折内常数|警报增量 MSE / 折内常数|",
        "|---|---:|---:|---:|---:|"]
    for k,row in summary["scoring"].items():
        vals = [f"{row[side][m]:.4f} / {row[side][b]:.4f}" for m,b in
                (("brier","constant"),("delta_mse","constant_delta_mse")) for side in ("win","risk")]
        lines.append(f"|{NAMES[k]}|"+"|".join(vals)+"|")
    lines += ["","Brier 按三套控制器等权计算，增量误差按两个替代项等权计算。折内常数逐臂计算，"
        "只取训练阵均值。所有误差越低越好。","", "## 分数收益能否持续","",
        "每列表示候选相对原策略的场上净分差变化，60、90、102 秒均在当拍发指令前读数。"
        "36 秒后 9.6 秒与首次实际请求后 9.6 秒可能不是同一时刻。后续效果包含真实后继决策。"
        "最后两列表示相对原策略的常规胜场差，以及新增或失去平局带来的金棋胜场差。",
        "", "|规则|45.6 秒|60 秒|90 秒|102 秒|120 秒|静止后|常规胜场差|金棋胜场差|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("early_tree","anticipate","nested","extra","joint","reg","short"):
        q = p[k]
        delta = "|".join(f"{q['time_delta'][j]:+.3f}" for j in (3,4,6,8,9,10))
        lines.append(f"|{NAMES[k]}|{delta}|{q['regular']:+d}|{q['gold']:+d}|")
    lines += ["","## 不同控制器库下的轨迹支持","",
       "duel294 用原策略、分招估值模型和移除新增反应通路的模型。其策略编号与 shift294 不可互换。"
       "模型冻结后，才在另一批已归档的真实局部前缀上重算 shift294 的请求。"
       "只有动作逐次匹配到相应决策点时，才沿该前缀继续核验。36 秒相符仅支持首个短窗口。"
       "整场必须在 36、60、90 秒均有同一条真实轨迹相符。该推断依赖两批共用的执行器、"
       "确定性物理、保护方式和终盘控制器，未新跑反事实局。", "",
       "|策略|总数|选择替代控制器|36 秒匹配|整程匹配|替代中整程匹配|匹配局净胜场|全体胜率差上下界|",
       "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k,v in transfer["policies"].items():
        name = "全量模型" if k=="selected" else NAMES[k]
        lo,hi = v["win_bounds"]
        lines.append(f"|{name}|{v['n']}|{v['chosen']}|{v['prefix'][0]}|{v['prefix'][2]}|"
                     f"{v['chosen_full']}|{v['known_net_wins']:+d}|[{lo:+.2%}, {hi:+.2%}]|")
    lines += ["","未支持部分按全部输到全部赢计算范围，它不是置信区间。原策略始终有对应轨迹，"
        "匹配子样本存在选择偏差，不可把其胜率当成完整部署效果。两批沿用相同对手库，未检验未知对手。",
        "", "## 复现和单车调用", "",
        "在仓库根目录执行以下命令。训练和迁移采用两个独立进程。已封存的训练入口会拒绝覆盖。"
        "另存完整输出目录后可在原路径重新训练。", "",
        "```powershell","D:/Anaconda/python.exe -B -m strategy_v2.finish294_fit",
        "D:/Anaconda/python.exe -B -m strategy_v2.finish294_transfer",
        "D:/Anaconda/python.exe -B -m strategy_v2.finish294_check",
        "D:/Anaconda/python.exe -B -m strategy_v2.finish294","```","",
        "离线接口只需 NumPy。策略编号 0、1、2 分别对应原策略、早盘树、首版 GRU。"
        "把策略编号保存到本局结束，不能把编号直接传给战术执行器。", "",
        "```python","from strategy_v2.finish294 import predict, forecast, choose_command",
        "from strategy_v2.shift294_trial import decide",
        "controller = predict(x36, plan36)  # 每局只选择一次",
        "detail = forecast(x36, plan36)",
        "action = choose_command(controller, decide(x_now, plan_now))  # 每次有新的观测",
        "```","",
        "候选动作生成还需要原两个控制器及 CPU ONNX Runtime。输出应交给原干预执行器，"
        "保留 9.6 秒运动保护与 whole294 的终盘切换。默认接口输出全量数据选出的研究方案，"
        "若选为原策略，forecast 仍提供联合树的旁路预测。","","## 方法来源","",
        "按完整棋阵区分内部选择和外部检验，参考 [scikit-learn 嵌套交叉验证]"
        "(https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)。"
        "联合监督使用 [ExtraTreesRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html)"
        " 的多输出回归。单层策略树借鉴 [policytree 的精确搜索](https://grf-labs.github.io/policytree/reference/policy_tree.html)"
        " 和 [Zhou、Athey、Wager 的多动作策略学习](https://arxiv.org/abs/1810.04778)，"
        "这里直接使用同局三支实测收益并加入叶节点警报限制，没有使用观测研究的倾向评分。"]
    return "\n".join(lines)+"\n"
