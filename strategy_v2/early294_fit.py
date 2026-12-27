"""CPU-only local conditional-effect model and whole-layout matched review.

ExtraTreesRegressor (Geurts et al.) predicts measured differences using directly
observed paired labels, not simulated opponent labels as model features.
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html
https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/ensemble/_forest.py
https://github.com/isl-org/DirectFuturePrediction (predict future measurements)
"""
from pathlib import Path

import numpy as np

from strategy_v2.both294 import infer
from strategy_v2.early294_trial import (
    OUT, SEED, TRAIN, BOARDS, TICKS, ARMS, H, CHECKS, ROLES, N, FIELDS, design)
from strategy_v2.pulse_data import digest, read, save, directions, events

SECONDS = (1.2,3.,6.,9.6)
LABELS = ("turn","back","leave","extra_back","extra_leave")
PARAM = dict(n_estimators=96,max_depth=10,min_samples_leaf=12,max_features=.25,
             n_jobs=2,random_state=461)


def check(d):
    # Same layouts for both sides, 12 roles and 3 times. No filtered rows on disk.
    n = BOARDS*2*len(ROLES)
    ids = np.arange(n*len(TICKS))
    expected = dict(side=ids%2,role=(ids%n)//(2*BOARDS),board=SEED+(ids//2)%BOARDS,
                    tick=np.asarray(TICKS)[ids//n])
    for k,v in expected.items():
        if not np.array_equal(d[k],v):
            raise ValueError("unexpected "+k)
    y = d["y"]
    if y.shape != (len(ids),N+1,H,len(FIELDS)) or not d["replay"].all():
        raise ValueError("bad replay or dimensions")
    if not np.array_equal(y[:,0],y[:,-1]) or (y[:,:,0,9:11]!=y[:,:1,0,9:11]).any():
        raise ValueError("non-matched replay or simultaneous command")
    if not np.array_equal(d["fresh"],d["x"][:,-1,6]>.5):
        raise ValueError("fresh flag mismatch")
    if (y[~d["fresh"]] != y[~d["fresh"],:1]).any():
        raise ValueError("intervention without fresh tracking")
    if not np.isfinite(y).all() or not np.isfinite(d["x"]).all():
        raise ValueError("non-finite")
    # Recall and its alternate continuation must coincide up to the first
    # exact control tick where an observed return changes 6 (cash) to 4 (cross).
    swap = crossing(y)
    before = np.cumsum(swap,1)==0
    if not np.array_equal(y[:,3][before],y[:,4][before]):
        raise ValueError("recall prefixes differ before actual response")
    return swap.any(1)


def crossing(y):
    s = y[:,:, :,13]
    return ((s[:,3]==6) & (s[:,4]==4) &
            (np.diff(y[:,4,:,16],axis=1,prepend=y[:,4,:1,16])>0))


def features(x,plan):
    """Public input contract x=[n,11,58], plan=[n,16] on own read player."""
    if x.shape[1:] != (11,58) or plan.shape != (len(x),16):
        raise ValueError("expected local [n,11,58] and own plan [n,16]")
    return np.column_stack((x.reshape(len(x),-1),plan)).astype("f")


def observations(d):
    # All referee data confined to supervised targets and audit.
    y = d["y"][:,:N]
    path = y[:,:,np.asarray(CHECKS)-1]
    net = path[...,2]-path[...,3]
    delta = net-net[:,:1]
    alerts = (path[...,4:7] > d["base"][:,None,None,4:7]).any(-1)
    restart = path[...,6] > d["base"][:,None,None,6]
    clean = ~restart[:,:,-1].any(1)
    cls = directions(y[...,9:11])
    turn = cls[:,1:]!=cls[:,:1]
    paired = events(d["base"],path[:,:,:3,:2])
    back,leave = paired[...,0],paired[...,1]
    reaction = np.stack((turn,back%2,leave%2,back==1,leave==1),-1)
    outcome = np.stack((delta[:,1:,-1],
                        alerts[:,1:,-1]*1.-alerts[:,:1,-1]),-1)
    return delta,alerts,restart,clean,reaction,outcome


def pack(model):
    # Same ragged storage and float64 threshold tests as both294.infer.
    ts = [e.tree_ for e in model.estimators_]
    start = np.cumsum([0]+[t.node_count for t in ts[:-1]], dtype=np.int32)
    w = dict(start=start, depth=np.array(max(t.max_depth for t in ts)))
    for k, attr in (("left","children_left"),("right","children_right")):
        w[k] = np.concatenate([j+np.where(getattr(t,attr)<0,np.arange(t.node_count),
                                getattr(t,attr)) for j,t in zip(start,ts)]).astype("i")
    w["col"] = np.concatenate([np.maximum(t.feature,0) for t in ts]).astype("i")
    w["cut"] = np.concatenate([t.threshold for t in ts])
    w["id"] = np.cumsum(np.concatenate([t.children_left<0 for t in ts]),dtype=np.int32)-1
    w["leaf"] = np.concatenate([t.value[t.children_left<0,:,0] for t in ts])
    return w


def fit(x,y,train,name,path):
    from sklearn.ensemble import ExtraTreesRegressor
    z = y[train].reshape(train.sum(),-1)
    scale = z.std(0).clip(min=.05)
    model = ExtraTreesRegressor(**PARAM).fit(x[train],z/scale)
    w = pack(model)
    w["leaf"] *= scale
    np.savez_compressed(path/(name+".npz"),**w)
    pred = infer(x,w)
    err = float(np.abs(pred-model.predict(x)*scale).max())
    if err>1.e-10:
        raise ArithmeticError(err)
    return pred.reshape(y.shape),dict(rows=int(train.sum()),error=err,
            weight_sha=digest(path/(name+".npz")),train_mean=z.mean(0).tolist())


def choose(pred,fresh,guard=True):
    value = pred[:,:,0]
    if guard:
        value = np.where(pred[:,:,1]<=0,value,-np.inf)
    # Include the unchanged controller at exactly zero. No minimum gain selected
    # from validation and no role-specific thresholds.
    a = np.column_stack((np.zeros(len(value)),value)).argmax(1)
    return np.where(fresh,a,0)


def predict(x,plan,path=OUT):
    """NumPy-only. Returns choice, [n,4,2] paired value/risk, [n,4,3,5] reaction."""
    obs = features(x,plan)
    def run(name):
        with np.load(Path(path)/(name+".npz"),allow_pickle=False) as f:
            return infer(obs,dict(f))
    pred = run("value").reshape(-1,N-1,2)
    react = run("response").reshape(-1,N-1,3,len(LABELS))
    return choose(pred,x[:,-1,6]>.5),pred,react


def ci(boards,values):
    if len(values)==0:
        return None
    ids,group = np.unique(boards,return_inverse=True)
    count = np.bincount(group)
    total = np.bincount(group,weights=values)
    k = np.random.default_rng(461).integers(0,len(ids),(8192,len(ids)))
    draws = total[k].sum(1)/count[k].sum(1)
    return dict(n=len(values),boards=len(ids),mean=float(values.mean()),
                ci95=np.percentile(draws,[2.5,97.5]).tolist())


def score_forecasts(tr,ev,y,p):
    from sklearn.metrics import roc_auc_score
    result = {}
    for k,name in enumerate(LABELS):
        for j,second in enumerate(SECONDS[:3]):
            c = y[tr,:,j,k].mean(0)[None,:]  # training control per action, time horizon
            target,prob = y[ev,:,j,k], p[ev,:,j,k]
            result[f"{name}_{second}"] = dict(
                rate=float(target.mean()),forecast=float(prob.mean()),
                brier=float(((target-prob)**2).mean()),constant=float(((target-c)**2).mean()),
                auc=float(roc_auc_score(target.ravel(),prob.ravel())) if np.ptp(target) else None)
    return result


def evaluate(d,path):
    from sklearn import __version__
    crossed = check(d)
    valid = d["valid"].all(1)
    fresh = d["fresh"]
    x = features(d["x"],d["plan"])
    delta,alert,restart,clean,y,z = observations(d)
    board = d["board"]
    train = valid & (board<SEED+TRAIN)
    test = valid & (board>=SEED+TRAIN)
    tr,ev = train & fresh, test & (d["role"]<8)
    if np.intersect1d(board[train],board[test]).size:
        raise ValueError("layout leakage")
    resp,f1 = fit(x,y,tr&clean,"response",path)
    value,f2 = fit(x,z,tr,"value",path)
    action = choose(value,fresh)
    verify,a,b = predict(d["x"],d["plan"],path)
    if not np.array_equal(action,verify) or not np.array_equal(a,value) or not np.array_equal(b,resp):
        raise ValueError("deployment roundtrip failed")
    np.savez_compressed(path/"predictions.npz",**{k:d[k] for k in ("board","role","side","tick")},
            train=train,test=test,action=action,fresh=fresh,response=resp,value=value,
            clean=clean,crossed=crossed)
    pure = ev & clean & fresh
    if not pure.any():
        raise ValueError("no held clean observations")
    summary = dict(sklearn=__version__,params=PARAM,train_boards=np.unique(board[train]).tolist(),
        test_boards=np.unique(board[test]).tolist(),fit_response=f1,fit_value=f2,
        kept=int(valid.sum()),total=len(valid),replay=int(d["replay"].sum()),
        clean_external=int(pure.sum()),external=int(ev.sum()),fresh_external=int((ev&fresh).sum()),
        forecast=score_forecasts(tr&clean,pure,y,resp),strata={},reaction={},
        decision_sha=digest(path/"predictions.npz"),labels=list(LABELS))
    for k,name in enumerate(("gain","risk")):
        prior = z[tr,:,k].mean(0)
        mask = ev & fresh
        summary[name+"_mse"] = dict(model=float(((value[mask,:,k]-z[mask,:,k])**2).mean()),
                                     constant=float(((prior-z[mask,:,k])**2).mean()))
    policies = {s:np.full(len(board),j) for j,s in enumerate(ARMS[:N])}
    policies.update(learned=action,unconstrained=choose(value,fresh,False))
    local = d["x"][:,-1]
    home = (local[:,2]*3>=2.08) & (np.abs(local[:,3])<.58)
    threat = local[:,2]*3<1.64
    bank = d["plan"][:,0]==8
    masks = dict(external=ev,selfplay=test&~ev,home=ev&fresh&home,
                 advanced=ev&fresh&threat,bank=ev&fresh&bank,clean=pure)
    for t in TICKS:
        mask = ev & (d["tick"]==t)
        masks[str(t)] = mask
        masks[str(t)+"_bank"] = mask & fresh & bank
        masks[str(t)+"_home"] = mask & fresh & home
        masks[str(t)+"_advanced"] = mask & fresh & threat
    for group,mask in masks.items():
        idx = np.flatnonzero(mask)
        if len(idx)==0:
            continue
        table = {}
        for name,a in policies.items():
            j = a[idx]
            gain = delta[idx,j]
            table[name] = dict(gain=ci(board[idx],gain[:,-1]),
                horizons=gain.mean(0).tolist(),actions=np.bincount(j,minlength=N).tolist(),
                alerts=int(alert[idx,j,-1].sum()),restarts=int(restart[idx,j,-1].sum()),
                new_alerts=int((alert[idx,j,-1]&~alert[idx,0,-1]).sum()),
                cleared_alerts=int((~alert[idx,j,-1]&alert[idx,0,-1]).sum()),
                better=int((gain[:,-1]>0).sum()),worse=int((gain[:,-1]<0).sum()))
        summary["strata"][group] = table
        ids = np.flatnonzero(mask&clean&fresh)
        if len(ids):
            # Back/leave are movement proxies. Strict gate transitions additionally
            # require ground truth occupancy to actually cross the guard rectangle.
            p = d["y"][ids,:N][:,:,np.asarray(CHECKS[:3])-1,:2]
            in_goal = (p[...,0]>=2.08) & (np.abs(p[...,1])<.58)
            start = (d["base"][ids,0]>=2.08) & (np.abs(d["base"][ids,1])<.58)
            change = np.linalg.norm(p[:,1:]-p[:,:1],axis=-1)
            def diff(which,opening):
                return dict(n=int(which.sum()),additional=(opening[which,1:] &
                    ~opening[which,:1]).mean(0).tolist() if which.any() else None,
                    prevented=(~opening[which,1:] & opening[which,:1]).mean(0).tolist()
                    if which.any() else None)
            summary["reaction"][group] = dict(labels=y[ids].mean(0).tolist(),n=len(ids),
                gap_m=change.mean(0).tolist(),depart=diff(start,~in_goal),return_gate=diff(~start,in_goal))
    same = ev & crossed
    summary["cross_vs_cash"] = dict(
        all=ci(board[ev],delta[ev,4,-1]-delta[ev,3,-1]),
        observed=ci(board[same],delta[same,4,-1]-delta[same,3,-1]),
        fresh_count=int((ev&fresh).sum()),
        additional_alerts=int((alert[ev,4,-1]&~alert[ev,3,-1]).sum()),
        avoided_alerts=int((~alert[ev,4,-1]&alert[ev,3,-1]).sum()))
    return summary


def render(q):
    group = q["strata"]
    lines = ["# 294 mm 早中盘同状态干预", "",
      f"重放逐拍一致 {q['replay']} 组，六支均健康 {q['kept']} / {q['total']}。"
      f"按棋阵分组，训练 {len(q['train_boards'])} 阵，留出 {len(q['test_boards'])} 阵。"
      f"留出外部八对手 {q['external']} 组，其中观测新鲜 {q['fresh_external']} 组，"
      f"再排除任一分支重置后剩 {q['clean_external']} 组用于行为分析。",
      "", "## 相对原打法的即时净分差", "",
      "主指标是固定物理、留出外部对手、9.6 秒时我方减对方的同状态净分差增量。"
      "保留重置，按棋阵 8192 次有放回重采样。警报指撞击、顶压或僵持重置中的任意一种。"
      "分数来自仿真场上实时门分，不能推断终局胜率。各时点分别从原打法分叉，未测试连续多次干预。",
      "", "|起点|策略|组数|1.2 s|3 s|6 s|9.6 s|95% 区间|警报组|新增 / 消除|",
      "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    names = ("延续","直攻","诱离换翼","逼回后照旧","逼回后换翼","局部预测 + 风险约束","无风险约束")
    for k,t in zip(("external","240","400","600","selfplay"),("全部","36 s","60 s","90 s","内部四对手")):
        for n,r in zip(names,group[k].values()):
            lo,hi = r["gain"]["ci95"]
            gains = "|".join(f"{v:+.3f}" for v in r["horizons"])
            lines.append(f"|{t}|{n}|{r['gain']['n']}|{gains}|[{lo:+.3f}, {hi:+.3f}]|"
                         f"{r['alerts']}|{r['new_alerts']} / {r['cleared_alerts']}|")
    s = q["cross_vs_cash"]["observed"]
    lines += ["", "## 回防后转线", "",
        (f"双方前缀一致，识别到对手回撤且实际切换 {s['n']} 组，来自 {s['boards']} 阵。"
         f"这些组换翼相对继续兑现的平均增量 {s['mean']:+.3f} 分，区间 "
         f"[{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]。") if s else "没有出现符合条件的回撤换翼。",
        "反应触发沿用 feint_plan 的位移、方向、新鲜度及威胁距离条件。回撤可能原本就会发生，"
        "只有相对延续新增的离门、回门可用于描述干预影响。",
        "", "## 可见线索能否预测反应", "",
        "下表按四个动作合并。改向取最后 0.9 秒平均指令的五类方向相对延续是否不同。"
        "回撤和离开按 pulse_data 的位移条件定义。实际门区进出另见 summary.json 中 reaction，"
        "门区为对手方向 x ≥ 2.08 m 且 |y| < 0.58 m。Brier 越低越好，基准是训练集每个动作的发生率。",
        "", "|事件|实际比例|预测比例|模型 Brier|基准 Brier|AUC|", "|---|---:|---:|---:|---:|---:|"]
    for key,row in q["forecast"].items():
        kind,sec = key.rsplit("_",1)
        title = ("改向","回撤","离开","新增回撤","新增离开")[LABELS.index(kind)]
        auc = "—" if row["auc"] is None else f"{row['auc']:.3f}"
        lines.append(f"|{title} {sec}s|{row['rate']:.2%}|{row['forecast']:.2%}|"
            f"{row['brier']:.4f}|{row['constant']:.4f}|{auc}|")
    lines += ["", "预测仅用本车最近 6 秒局部观测及自身策略记忆。策略选择在预估警报风险不增时"
        "取预期净增分最高的正收益动作，否则原样继续。反应预测单独检验，不当作奖励。"
        "强制动作均叠加已有七速度避碰，与延续相比包含避碰变化。时点和状态分层为探索性分析。",
        "", "建模参考 [scikit-learn ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html)"
        " 和 [Direct Future Prediction](https://github.com/isl-org/DirectFuturePrediction)。"]
    return "\n".join(lines)+"\n"


def main():
    from threadpoolctl import threadpool_limits
    meta = read(OUT/"manifest.json")
    if meta["smoke"] or read(OUT/"design.json") != design() or meta["protocol"] != design():
        raise ValueError("protocol")
    if digest(OUT/"data.npz") != meta["sha"]:
        raise ValueError("archive hash")
    if (OUT/"summary.json").exists():
        raise FileExistsError("review already completed")
    with np.load(OUT/"data.npz",allow_pickle=False) as f, threadpool_limits(2):
        report = evaluate(dict(f),OUT)
    report["data_sha"] = meta["sha"]
    (OUT/"review.md").write_text(render(report),"utf8")
    save(OUT/"summary.json",report)
    print("external",report["strata"]["external"]["learned"])
    print("cross",report["cross_vs_cash"])


if __name__ == "__main__":
    main()
