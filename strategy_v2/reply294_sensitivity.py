"""Offline diagnostics only. No model inference, training, sensor or GPU imports.
Inputs are the frozen per-domain output, outcomes and choices NPZ files.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json
import numpy as np

ROOT=Path(__file__).resolve().parent/"results"/"reply294"
SETS=("fixed","noise")
STAGES=("mid","late")
MOVES=("continue","clear","deliver")
BINS=("lt150","150to449","ge450")
TITLES=("＜150","150 至不足 450","≥450")
FILES=("output","outcomes","choices")
METHODS=("whole","commit")
MM=150

def require(ok,reason):
    if not ok:raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(root,tag):
    folder=root/tag
    sources={k:digest(folder/(k+".npz")) for k in FILES}
    manifest=folder/"results.json"
    if manifest.exists():
        m=json.loads(manifest.read_text("utf-8"))
        require(all(m[k]==v for k,v in sources.items()),"digest mismatch "+tag)
    data=[]
    for k in FILES:
        with np.load(folder/(k+".npz"),allow_pickle=False) as f:
            data.append(dict(f))
    z,d,a=data
    n=len(d["board"]);r=np.arange(n)
    require(n>0 and all(len(v)==n for x in data for v in x.values()),"row count")
    require(len(set(zip(d["board"],d["role"],d["side"])))==n,"duplicate design row")
    require(np.array_equal(np.unique(d["side"]),[0,1]),"teams")
    require(np.array_equal(np.unique(d["role"][d["role"]<8]),np.arange(8)),"opponents")
    require(all(np.isfinite(v).all() for v in z.values()),"nonfinite prediction")
    require(np.all(d["alert"]==(d["warnings"]>0)),"102 s alert")
    require(np.all(d["match_alert"]==(d["match_warnings"]>0)),"match alert")
    for name in ("reply",*METHODS):
        path=a[name]
        require(np.isin(path,np.arange(9)).all(),"choice ID")
        require(np.array_equal(d["sequence"][r,path],9*d["first"]+path),"executed sequence differs")
    u,v=a["reply"],a["commit"]
    require(np.array_equal(u//3,v//3),"commit should use same 105 action")
    require(np.array_equal(v%3,np.where(d["fresh"],z["opening"],0)),"commit freshness")
    require(np.array_equal(u,3*z["mid_chosen"]+z["late_chosen"]),"selected branch")
    for k in STAGES:
        ok=z[k+"_eligible"]
        require(ok.dtype==np.bool_ and not np.any(ok&((d["role"]>=8)|~z[k+"_forecast"])),"ineligible")
    return data,sources


def auc(score,y):
    y=y.ravel().astype(bool)
    pos=int(y.sum())
    if not 0<pos<len(y):return None
    _,j,c=np.unique(score.ravel(),return_inverse=True,return_counts=True)
    ranks=(c.cumsum()-(c-1)/2.)[j]
    return float((ranks[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos)))


def acc(a,y):
    if not y.size:return None
    return float((a.argmax(-1)==y).mean())


def signed_stat(a,y):
    return dict(accuracy=acc(a,y),brier=float(np.square(a-np.eye(3)[y]).sum(-1).mean()),
        counts=np.bincount(y.ravel(),minlength=3).tolist())


def binary_stat(p,y):
    return dict(n=int(y.size),positive=int(y.sum()),auc=auc(p,y),
        brier=float(np.square(p.astype(float)-y.astype(float)).mean()))


def exact_labels(s):
    # Recover the integral qmm coordinates before applying any threshold.
    grid=s["loc"].astype(np.float64)*1000.
    mm=np.rint(grid).astype(np.int64)
    require(np.max(abs(grid-mm))<.001,"not a millimetre trajectory")
    delta=mm[:,1:]-mm[:,:1]
    dx=delta[...,0];dsq=np.square(delta).sum(-1)
    signs=np.where(dx>=MM,2,np.where(dx<=-MM,0,1))
    moved=dsq>=MM**2
    require(not ((signs!=s["signs"])&(abs(dx)!=MM)).any(),"unexpected x-label disagreement")
    require(not ((moved!=s["moved"])&(dsq!=MM**2)).any(),"unexpected radial-label disagreement")
    pair=s["pair"]
    require((pair[:,0]//5==pair[:,1]//5).all(),"bad common branch")
    shift=pair//5!=pair%5
    return dx,dsq,signs,moved,shift


def precision(s,d,eligible,exact):
    dx,dsq,signs,moved,shift=exact
    out={}
    for j,horizon in enumerate((3,6)):
        old=s["signs"][:,:,j];oldm=s["moved"][:,:,j]
        new=signs[:,:,j];newm=moved[:,:,j]
        act=s["chosen"]
        chosen=(act[:,None]==np.array([1,2]))&eligible[:,None]
        changed=eligible[:,None]&((new!=old)|(newm!=oldm))
        cases=[]
        for i,v in zip(*np.nonzero(changed)):
            cases.append(dict(board=int(d["board"][i]),role=int(d["role"][i]),side=int(d["side"][i]),
                action=MOVES[v+1],selected=bool(chosen[i,v]),dx_mm=int(dx[i,v,j]),
                squared_mm=int(dsq[i,v,j]),old=int(old[i,v]),exact=int(new[i,v]),
                moved_old=bool(oldm[i,v]),moved_exact=bool(newm[i,v])))
        def stats(y,b):
            return dict(effect=signed_stat(s["effect"][eligible,:,j],y[eligible]),
                        displaced=binary_stat(s["displaced"][eligible,:,j],b[eligible]),
                        chosen_displaced=int(b[chosen].sum()),
                        chosen_signs=np.bincount(y[chosen],minlength=3).tolist())
        out[str(horizon)]=dict(pairs=2*int(eligible.sum()),selected=int(chosen.sum()),
            at_x_boundary=int((abs(dx[eligible,:,j])==MM).sum()),at_radius_boundary=int((dsq[eligible,:,j]==MM**2).sum()),
            changed_x=int((new[eligible]!=old[eligible]).sum()),changed_radius=int((newm[eligible]!=oldm[eligible]).sum()),
            old=stats(old,oldm),exact=stats(new,newm),cases=cases)
    return out


def actual_loss(d,index):
    r=np.arange(len(index))
    regular=d["regular"][r,index]
    final=np.where(regular<0,d["gold"],regular)
    valid=d["valid"][r,index]&(d["role"]<8)
    require(np.array_equal((final==d["side"])[valid],d["win"][r,index][valid]),"winner")
    return final==1-d["side"]


def paired(d,a,base,name,k=None):
    # At t111 the comparator may have reached another parent. Its observation is
    # then absent from the exported cache. Never borrow the reply observation.
    u,v=a["reply"],a[name];r=np.arange(len(u))
    same=(u//3==v//3) if k=="late" else np.ones(len(u),bool)
    valid=base&same&d["valid"][r,u]&d["valid"][r,v]
    first=u//3 if k=="mid" else u%3
    prev=v//3 if k=="mid" else v%3
    changed=(first!=prev) if k is not None else (u!=v)
    alert=d["alert"];match=d["match_alert"];win=d["win"]
    wu,wv=win[r,u],win[r,v]
    lu,lv=actual_loss(d,u),actual_loss(d,v)
    events=dict(path_changed=(u!=v),changed_now=changed,
        plus=wu&~wv,minus=wv&~wu,loss_to_win=wu&lv,win_to_loss=wv&lu,
        alert_added=alert[r,u]&~alert[r,v],alert_cleared=alert[r,v]&~alert[r,u],
        match_added=match[r,u]&~match[r,v],match_cleared=match[r,v]&~match[r,u])
    def counts(mask):
        return dict(n=int(mask.sum()),**{key:int((mask&y).sum()) for key,y in events.items()})
    summary=counts(valid)
    summary.update(different_parent=int((base&~same).sum()),invalid=int((base&same&~valid).sum()),
        win=[int(wu[valid].sum()),int(wv[valid].sum())],
        alert=[int(alert[r,u][valid].sum()),int(alert[r,v][valid].sum())],
        match_alert=[int(match[r,u][valid].sum()),int(match[r,v][valid].sum())])
    if k is not None:
        summary.update(switched=counts(valid&changed),by_action={
            label:counts(valid&(first==j)) for j,label in enumerate(MOVES)},
            from_baseline_to_reply=np.bincount((3*prev+first)[valid],minlength=9).reshape(3,3).tolist())
    return summary


def bucket(s,d,a,mask,k,dist,exact):
    dx,dsq,signs,moved,shift=exact
    def distance(x):
        return float(np.linalg.norm(x[mask]-s["xy"][mask],axis=-1).mean()*1000.) if mask.any() else None
    z=dict(n=int(mask.sum()),boards=int(np.unique(d["board"][mask]).size),
           innovation_median_mm=float(np.median(dist[mask])) if mask.any() else None,
           prior_error_mean_mm=distance(s["prior"][:,:2]),observed_error_mean_mm=distance(s["now_at"]),
           previous_direction_accuracy=acc(s["previous"][mask],s["prev"][mask]),
           chosen=np.bincount(s["chosen"][mask],minlength=3).tolist(),
           actions={},comparisons={name:paired(d,a,mask,name,k) for name in METHODS})
    for i,name in enumerate(MOVES):
        chosen=mask&(s["chosen"]==i)
        y=s["pair"][:,0]//5 if i==0 else s["pair"][:,i-1]%5
        p=s["original"] if i==0 else s["joint"][:,i-1].reshape(-1,3,5,5).sum(-2)
        rec=dict(chosen=int(chosen.sum()),acc_1p2_3_6=[acc(p[mask,j],y[mask,j]) for j in range(3)])
        if i>0:
            v=i-1
            for j,t in enumerate(("3","6")):
                b=shift[:,v,j+1];g=moved[:,v,j];target=signs[:,v,j]
                rec[t]=dict(turn=int(b[mask].sum()),displaced=int(g[mask].sum()),
                     chosen_turn=int(b[chosen].sum()),chosen_displaced=int(g[chosen].sum()),
                     chosen_turn_without_displacement=int((b&~g&chosen).sum()),
                     chosen_signs=np.bincount(target[chosen],minlength=3).tolist(),
                     effect_accuracy=acc(s["effect"][mask,v,j],target[mask]),
                     turn_auc=auc(s["turn"][mask,v,j+1],b[mask]),
                     displacement_auc=auc(s["displaced"][mask,v,j],g[mask]))
        z["actions"][name]=rec
    return z


def analyse(data):
    z,d,a=data
    ext=d["role"]<8
    result=dict(external=int(ext.sum()),layouts=int(np.unique(d["board"]).size),
                primary={name:paired(d,a,ext,name) for name in METHODS},stages={})
    for k in STAGES:
        s={key[len(k)+1:]:v for key,v in z.items() if key.startswith(k+"_")}
        eligible=s["eligible"]
        # Compare forecast to the current estimator, never threshold hindsight xy.
        dist=np.linalg.norm(s["prior"][:,:2].astype(np.float64)-s["now_at"],axis=-1)*1000.
        exact=exact_labels(s)
        idx=np.searchsorted([150.,450.],dist,side="right")
        parts={name:bucket(s,d,a,eligible&(idx==j),k,dist,exact) for j,name in enumerate(BINS)}
        require(sum(q["n"] for q in parts.values())==int(eligible.sum()),"bin coverage")
        for q in parts.values():
            for v in q["comparisons"].values():
                require(v["n"]+v["different_parent"]+v["invalid"]==q["n"],"pair count")
                if k=="late":require(v["path_changed"]==v["changed_now"],"late parent mismatch")
        result["stages"][k]=dict(n=int(eligible.sum()),precision=precision(s,d,eligible,exact),bins=parts)
    return result


def crosscheck(result,manifest):
    """An optional exact match back to the original denominator / classification audit."""
    if not manifest.exists():return
    original=json.loads(manifest.read_text("utf-8"))
    for name,key in (("whole","primary"),("commit","commit")):
        u=original["stats"][key]
        s=u["changes"]["reply_"+name]
        x=result["primary"][name]
        require(x["n"]==u["n"] and x["path_changed"]==s["moved"] and
                x["plus"]==s["plus"] and x["minus"]==s["minus"] and
                x["alert_added"]==s["added"] and x["alert_cleared"]==s["cleared"],"paired counts")
    for k in STAGES:
        for t,v in result["stages"][k]["precision"].items():
            p=original["predictions"][k][t]
            require(abs(p["toward"]["brier"]-v["old"]["effect"]["brier"])<1.e-7 and
                    abs(p["displaced"]["auc"]-v["old"]["displaced"]["auc"])<1.e-7,
                    "original labelled metrics")


def report(root):
    traces={};sets={}
    for tag in SETS:
        sets[tag],traces[tag]=read(root,tag)
    require(not np.intersect1d(*(sets[k][1]["board"] for k in SETS)).size,"layout overlap")
    both=[{k:np.concatenate([v[k] for v in group]) for k in group[0]} for group in zip(*sets.values())]
    domains={k:analyse(v) for k,v in list(sets.items())+[("combined",both)]}
    for tag in SETS:crosscheck(domains[tag],root/tag/"results.json")
    return dict(schema=1,sha256=traces,source=digest(Path(__file__)),
        actions=list(MOVES),pairs_order=["reply","comparator"],effect_order=["away","neutral","toward"],
        filter="role<8 and original eligible. Further require paired valid endpoints and common 105 action for the 111 comparison.",
        units="mm. Innovation norm uses forecast prior minus current local estimate. Post-hoc, no model or action changes.",
        domains=domains)

def text(result):
    domains=result["domains"];summary=domains["combined"];st=summary["stages"]
    p=summary["primary"]["whole"];c=summary["primary"]["commit"]
    def stage(k):return 105 if k=="mid" else 111
    def fmt(x):return "—" if x is None else f"{x:.1f}"
    def score(x):return "—" if x is None else f"{x:.5f}"
    def mix(values):return " / ".join(map(str,values))
    def event(v):return f'{v["plus"]} / {v["minus"]}'
    def strict(v):return f'{v["loss_to_win"]} / {v["win_to_loss"]}'
    def warnings(v):return f'{v["alert_added"]} / {v["alert_cleared"]}'
    def row(*cols):return "|"+"|".join(map(str,cols))+"|"
    all_thresholds=[v for k in STAGES for v in st[k]["precision"].values()]
    sx=sum(u["changed_x"] for u in all_thresholds)
    sr=sum(u["changed_radius"] for u in all_thresholds)
    n=sum(u["pairs"] for u in all_thresholds)
    edits=sum(b["comparisons"]["commit"]["changed_now"] for b in st["late"]["bins"].values())
    lo=sum(b["comparisons"]["whole"]["different_parent"] for b in st["late"]["bins"].values())
    lines=[
       "# 对手反应诊断与 150 mm 边界复核",
       "",
       f"固定与扰动场地共 {summary['layouts']} 种布局。外部对手有效配对里，reply 对 whole 净胜 {p['plus']-p['minus']:+d} 场，102 秒后新增预警的场次数净变化 {p['alert_added']-p['alert_cleared']:+d}。对 commit 净胜 {c['plus']-c['minus']:+d} 场。下列分组是赛后诊断，不能据此挑选新门限或认定原因。",
       "",
       "## 全部外部对局",
       "",
       "每行按布局、对手和红白方配对，要求双方所选路径都有有效结果。包含常规时间打平后的共用金球结果。主口径把未决计作未胜，严格翻局只数已确定的一负一胜。全场预警含金球，后段预警从 102 秒起计，两列都按有无预警的场次数统计。",
       "",
       "|场地|对照|有效配对|路径不同|胜场 新 / 旧|未胜转胜 / 胜转未胜|严格负转胜 / 胜转负|后段新增 / 消除|全场新增 / 消除|",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,title in zip((*SETS,"combined"),("固定","扰动","合计")):
        for name in METHODS:
            u=domains[key]["primary"][name]
            lines.append(row(title,name,u["n"],u["path_changed"],mix(u["win"]),event(u),strict(u),warnings(u),
                f'{u["match_added"]} / {u["match_cleared"]}'))
    lines.extend(["","## 整毫米复算","",
       f"在同一决策点、同一父状态内，将清棋和送棋分别与继续比较。两个候选、两个预测时刻累计 {n} 条记录，不能当成独立场次。先把封存的米制位置四舍五入回原始整数毫米，再比较 Δx ≥ 150、Δx ≤ −150 及 Δx² + Δy² ≥ 22500。共修正 {sx} 条纵向类别和 {sr} 条二维位移标签。只复算评测标签，模型输入、动作、终局及预警均未更改。训练时沿用的旧标签对模型参数的影响无法通过这次复算确定。",
       "",
       "|决策秒|预测秒|候选记录|恰在纵向 / 径向边界|纵向 / 径向改标|纵向准确率 原 / 新|纵向 Brier 原 / 新|位移 AUC 原 / 新|",
       "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    def span(v,*keys):
        values=[]
        for version in ("old","exact"):
            x=v[version]
            for k in keys:x=x[k]
            values.append(score(x))
        return mix(values)
    for k in STAGES:
        for time,v in st[k]["precision"].items():
            lines.append(row(stage(k),time,v["pairs"],mix((v["at_x_boundary"],v["at_radius_boundary"])),
                mix((v["changed_x"],v["changed_radius"])),span(v,"effect","accuracy"),
                span(v,"effect","brier"),span(v,"displaced","auc")))
    lines.extend(["","## 先验与当前观测相差多远","",
        "分组量是预测对手当前坐标 prior[:2] 与本车当前局部估计 now_at 的二维距离，单位 mm。直接按未取整的距离分成 [0,150)、[150,450)、[450,∞)。仿真真值 xy 只用于回看两者的平均定位误差。105 秒使用 96 至 102 秒历史及已知动作，111 秒使用 102 至 105 秒历史及已知动作，近窗分别是 102 至 105、108 至 111 秒。",
        "",
        "统计沿用 output 内的 eligible，限外部八种对手、观测有效、分支唯一且相应常规轨迹健康。每个阶段只取 reply 实际到达的父状态。动作依次为继续、清棋、送棋。对手改向取未来第 3 秒末的最近 6 个控制周期请求速度均值，按停、守、攻、上、下分箱，与同父继续路径对照。位移看两条路径上的对手中心相差是否达 150 mm。继续动作本身是参照。",
        "",
        "|决策秒|先验差 mm|样本|先验 / 当前对真值平均误差 mm|执行 继续 / 清 / 送|选清 改向 / 位移|选送 改向 / 位移|改向但位移不足|",
        "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for k in STAGES:
        for name,label in zip(BINS,TITLES):
            b=st[k]["bins"][name]
            y=[b["actions"][a]["3"] for a in MOVES[1:]]
            lines.append(row(stage(k),label,b["n"],mix(map(fmt,(b["prior_error_mean_mm"],b["observed_error_mean_mm"]))),
                mix(b["chosen"]),*(mix((t["chosen_turn"],t["chosen_displaced"])) for t in y),
                sum(t["chosen_turn_without_displacement"] for t in y)))
    lines.extend(["","## 同一父状态下，改判带来什么结果","",
        f"105 秒从相同开局比较 reply 与 whole，可能还有 111 秒的后续变化。111 秒只比较 105 秒实际动作相同的配对，排除 {lo} 条与 whole 父动作不同的记录。commit 与 reply 在 105 秒相同，保留当时预定的 111 秒计划并执行同一观测时效门控。111 秒合格配对中有 {edits} 次改判。不能跨组或跨阶段累加翻局。",
        "",
        "|决策秒|先验差 mm|对照|有效配对|当下改判 / 整条路径改变|当下改判中严格负转胜 / 胜转负|当下改判中后段新增 / 消除|整条路径严格负转胜 / 胜转负|",
        "|---:|---|---|---:|---:|---:|---:|---:|"])
    for k in STAGES:
        for name,label in zip(BINS,TITLES):
            for match in METHODS:
                if k=="mid" and match=="commit":continue
                v=st[k]["bins"][name]["comparisons"][match]
                lines.append(row(stage(k),label,match,v["n"],mix((v["changed_now"],v["path_changed"])),
                                 strict(v["switched"]),warnings(v["switched"]),strict(v)))
    lines.extend(["","## 复算与限制","",
       "来自 [固定](fixed/) 与 [扰动](noise/) 目录下的 output.npz、outcomes.npz、choices.npz。逐文件 SHA-256、各域同口径统计、全部改标案例及选中标志见 [sensitivity.json](sensitivity.json)。按 domains → combined → stages → late → bins → ge450 查 111 秒大偏差组。comparisons 下的 from_baseline_to_reply 行是旧动作、列是新动作。actions 下区分全候选与所选分支，并保留第 6 秒指标。",
       "",
       "用 [独立脚本](../../reply294_sensitivity.py) 和 NumPy 即可复算。项目根目录运行 `python -B -m strategy_v2.reply294_sensitivity --check` 校验已发布结果。另存可加 `--out 新目录`。若保留 results.json 会同时核对原始归档摘要。",
       "",
       "这批数据来自模拟器。两次诊断可共享同一场对局，未按误差档做预注册检验。高偏差可来自双方动作、遮挡、估计误差与仿真差异。对手请求改向不等于判断出其真实意图，位置差也可能由物理碰撞造成。按所选动作分组存在选择偏差，不能解释为单一动作的独立因果效应。"])
    return "\n".join(lines)+"\n"


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return type(b) in (float,int) and abs(a-b)<1.e-6
    return a==b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    root=args.source
    out=args.out or root
    summary=report(root)
    body=text(summary)
    payload=json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    file=out/"sensitivity.json";doc=out/"反应诊断.md"
    if args.check:
        stored=json.loads(file.read_text("utf8"))
        require(close(summary,stored),"diagnostic mismatch")
        require(doc.read_text("utf-8")==text(stored),"report mismatch")
    else:
        if file.exists() or doc.exists():raise FileExistsError(out)
        out.mkdir(parents=True,exist_ok=True)
        with file.open("x",encoding="utf-8",newline="\n") as f:f.write(payload)
        with doc.open("x",encoding="utf-8",newline="\n") as f:f.write(body)
    for k in STAGES:
        v=summary["domains"]["combined"]["stages"][k]
        print(k,v["n"],"changed x and radius",[(p["changed_x"],p["changed_radius"]) for p in v["precision"].values()])
    print("checked" if args.check else "saved",file,doc)


if __name__=="__main__":main()
