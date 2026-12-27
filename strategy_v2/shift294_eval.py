"""CPU readback and paired game results. No fitting and no use of GPU simulation."""
import numpy as np
from strategy_v2.shift294_trial import (
    ARMS, ALL, H, SETS, STEPS, TICKS, OUT, SEAL, FIELDS, layout, seal, decide)
from strategy_v2.pulse_data import digest,read,save


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def scores(d):
    # Same strict thresholds as reserve_data.scores. Keep the CPU path free of Warp.
    q = d["settled"][:,:,4:].reshape(len(d["side"]),4,32,3)
    x,y = q[...,0],q[...,1]
    color = d["color"][:,None]
    goal = (y>.7335)&(y<1.2665)&np.where(color==1,(x>.0335)&(x<.3665),(x>2.6335)&(x<2.9665))
    return np.stack([(goal*d["value"][:,None]*(color==1+s[:,None,None])).sum(-1)
                    for s in (d["side"],1-d["side"])],-1)


def capacity(peaks,n):
    from strategy_v2.stable294_capacity import IGNORED,NJ,NCON
    a = np.asarray(peaks,dtype=np.int64).reshape(-1,3)
    require(((a[:,0]<n*NCON)&(a[:,1]<NJ)&((a[:,2]&~IGNORED)==0)).all(),"capacity exceeded")
    return a.max(0).tolist()


def inspect(tag,d):
    from strategy_v2.stable294_capacity import check_peaks
    for k,v in layout(tag).items():
        require(np.array_equal(d[k],v),"wrong ordering "+k)
    n = len(d["side"])
    r,a = np.arange(n),d["repeat"]
    cap = capacity(d["peaks"],n)
    for j,peak in enumerate(d["peaks"]):
        slot = (r,d["order"][:,j])
        require(check_peaks(peak,d["overflow"][slot],d["health"][slot])["capacity_clear"],
                "live batch capacity")
    valid = d["valid"]
    require(np.array_equal(valid,d["health"]==0),"validity flags")
    require(np.array_equal(valid,d["points"]>=0),"validity points")
    require((d["stats"][:,:,2][valid]>0).all(),"unsettled valid")
    require(np.array_equal(scores(d)[valid],d["score"][valid]),"settled score")
    diff = d["score"][:,:,0]-d["score"][:,:,1]
    w = np.where(diff==0,-1,np.where(diff>0,d["side"][:,None],1-d["side"][:,None]))
    require(np.array_equal(w[valid],d["regular"][valid]),"regular winner")
    require(np.array_equal(d["points"][valid],.5+.5*np.sign(diff[valid])),"regular points")
    require((d["risk"]==d["fouls"][r[:,None],np.arange(4)[None],d["side"][:,None]]).all(),
             "warning side")
    y = d["y"]
    require(y.shape==(n,4,STEPS,len(FIELDS)),"trajectory dimensions")
    require((d["risk"][valid]==y[:,:,-1,4:7][valid]).all(),"final warning mismatch")
    require((d["at_stop"][valid]==y[:,:,-1,2:4][valid]).all(),"horn mismatch")
    require((y[:,:,0,9:11]==y[:,:1,0,9:11]).all(),"non-simultaneous first command")
    require((d["x"][:,:,0]==d["x"][:,:1,0]).all() and
            (d["plan"][:,:,0]==d["plan"][:,:1,0]).all(),"different local prefix")
    require((d["fresh"][:,:,:3]==(d["x"][:,:,:,-1,6]>.5)).all(),"sensor timestamp")
    actual = np.column_stack((np.broadcast_to(np.arange(3),(n,3)),a))
    require(np.array_equal(actual,d["actual"]),"replay assignment")
    chosen = np.take_along_axis(d["proposed"],actual[:,:,None,None],axis=3)[...,0]
    require(np.array_equal(chosen,d["action"][:,:,:3]),"early policy routing")
    require(np.isin(chosen,np.arange(5)).all() and np.isin(d["action"][:,:,3:],np.arange(3)).all()
            and not d["action"][~d["fresh"]].any(),"illegal or stale action")
    enabled = np.zeros((n,4,STEPS),bool)
    for j,t in enumerate(TICKS):
        enabled[:,:,t-TICKS[0]:t-TICKS[0]+H] = (chosen[:,:,j]>0)[:,:,None]
    for j,t in enumerate(ALL[3:]):
        enabled[:,:,t-TICKS[0]:] |= (d["action"][:,:,3+j]>0)[:,:,None]
    require(not y[...,19][~enabled].any(),"velocity guard outside intervention")
    # Invalid rows are recorded. A valid sibling must still have a valid replay.
    live = valid[r,a]|valid[:,3]
    require(d["raw_match"][live].all(),"valid qpos/qvel or command replay drift")
    for k in ("actual","action","fresh","y","x","plan","proposed","health","valid","fouls",
              "stats","score","speed","settled","state","opponent","points","regular"):
        require(np.array_equal(d[k][r,a][live],d[k][:,3][live]),"valid replay drift "+k)
    identical = 0
    for first,second in ((0,1),(0,2),(1,2)):
        same = valid[:,first]&valid[:,second]
        for j,t in enumerate(ALL):
            u = ALL[j+1] if j+1<len(ALL) else 800
            same &= d["action"][:,first,j]==d["action"][:,second,j]
            sl = slice(t-TICKS[0],u-TICKS[0])
            require(np.array_equal(y[same,first,sl],y[same,second,sl]),"equal-control trajectories differ")
        require(np.array_equal(d["settled"][same,first],d["settled"][same,second]),"equal-control final")
        identical += int(same.sum())
    return dict(peak=cap,valid=int(valid.sum()),regulation=int(valid.size),
        verified=int(live.sum()),invalid_both=int((~live).sum()),raw_equal=int(d["raw_match"].sum()),
        replay_by_policy=np.bincount(a[live],minlength=3).tolist(),same_policy_pairs=identical)


def outcomes(d,g):
    n,m = len(d["side"]),len(g["board"])
    require((d["role"]<8).sum()==m and np.array_equal(d["board"][:m]+800000,g["board"]),"gold order")
    require(np.array_equal(g["valid"].astype(bool),g["health"]==0),"gold health")
    require(np.isin(g["winner"],[-1,0,1]).all(),"gold labels")
    regular = d["regular"]
    active = (regular[:m]==-1)&d["valid"][:m]
    valid = d["valid"].copy()
    valid[:m] &= ~active|g["valid"].astype(bool)[:,None]
    final = regular.copy()
    final[:m] = np.where(active,g["winner"][:,None],regular[:m])
    risk = d["risk"].astype(np.int64)
    alerts = risk.copy()
    alerts[:m] += active[:,:,None]*g["foul_counts"][np.arange(m),d["side"][:m]][:,None,:]
    side = d["side"][:,None]
    return dict(board=d["board"],external=d["role"]<8,valid=valid,reg_valid=d["valid"],
        reg_win=regular==side,reg_tie=regular==-1,win=final==side,tie=final==-1,
        reg_alert=risk.sum(2)>0,alert=alerts.sum(2)>0,warnings=alerts,action=d["action"],
        gold_calls=int(active[:,:3].sum()),gold_invalid=int((g["health"]!=0).sum()))


def bootstrap(parts):
    rng = np.random.default_rng(470)
    num = np.zeros(16384)
    den = np.zeros(16384)
    boards = 0
    for ids,x in parts:
        seq,index = np.unique(ids,return_inverse=True)
        boards += len(seq)
        if not len(seq):
            continue
        samples = rng.integers(0,len(seq),(len(num),len(seq)))
        num += np.bincount(index,weights=x)[samples].sum(1)
        den += np.bincount(index)[samples].sum(1)
    if not boards:
        raise ValueError("no healthy strata")
    ratio = num/den
    return dict(boards=boards,ci95=np.percentile(ratio,[2.5,97.5]).tolist(),
                ci975=np.percentile(ratio,[1.25,98.75]).tolist())


def table(domains,external=True,reg=False,pair=None):
    valid = "reg_valid" if reg else "valid"
    use = [d[valid][:,[0,pair] if pair else range(4)].all(1)&(d["external"]==external) for d in domains]
    def merge(key):
        return np.concatenate([d[key][ok] for d,ok in zip(domains,use)])
    win,tie,alert = [merge(("reg_" if reg else "")+k) for k in ("win","tie","alert")]
    a = merge("action")[:,:,:3]
    n = len(win)
    result = dict(n=n,arms={},contrast={})
    if not n:
        return result
    for j in ([0,pair] if pair else range(3)):
        name = ARMS[j]
        w,t = int(win[:,j].sum()),int(tie[:,j].sum())
        decisions = a[:,j]
        row = dict(win=w,tie=t,loss=n-w-t,rate=w/n,points=(w+.5*t)/n,alerts=int(alert[:,j].sum()),
            interventions=np.bincount((decisions>0).sum(1),minlength=4).tolist(),
            choices=[np.bincount(v,minlength=5).tolist() for v in decisions.T])
        if not reg:
            row.update(warnings=merge("warnings")[:,j].sum(0).tolist(),
                       regulation_draws=int(merge("reg_tie")[:,j].sum()))
        result["arms"][name] = row
        if j:
            key = "reg_win" if reg else "win"
            parts = [(d["board"][ok],d[key][ok,j].astype(int)-d[key][ok,0])
                     for d,ok in zip(domains,use)]
            c = bootstrap(parts)
            c.update(gain=float((win[:,j].astype(int)-win[:,0]).mean()),
                plus=int((win[:,j]&~win[:,0]).sum()),minus=int((win[:,0]&~win[:,j]).sum()),
                new=int((alert[:,j]&~alert[:,0]).sum()),cleared=int((~alert[:,j]&alert[:,0]).sum()))
            result["contrast"][name] = c
    return result


def read_archive(tag,kind):
    folder = OUT/tag
    m = read(folder/(kind+".json"))
    source = folder/(kind+".npz")
    require(m["tag"]==tag and m["kind"]==kind and m["sha"]==digest(SEAL),"seal")
    require(digest(source)==m["data_sha"],"archive digest")
    with np.load(source,allow_pickle=False) as f:
        return dict(f),m


def archive(tag):
    from strategy_v2.stable294_capacity import check_peaks
    d,info = read_archive(tag,"play")
    g,gold = read_archive(tag,"gold")
    require(info["engine"]==gold["engine"],"engine differs between phases")
    detail = inspect(tag,d)
    require(info["replay"]==detail,"replay proof")
    detail["gold_peak"] = capacity(g["peaks"],len(g["board"]))
    require(check_peaks(g["peaks"],g["overflow"],g["health"])["capacity_clear"],"gold capacity")
    # Use the live execution batch order also when checking the CPU inference.
    # This avoids attributing small ORT batch rounding differences to gameplay.
    idx = np.arange(len(d["side"]))
    for slot in range(4):
        arm = d["order"][:,slot]
        for j in range(3):
            pred = decide(d["x"][idx,arm,j],d["plan"][idx,arm,j])
            require(np.array_equal(pred,d["proposed"][idx,arm,j]),"decision replay")
    out = outcomes(d,g)
    detail.update(gold_calls=out["gold_calls"],gold_invalid=out["gold_invalid"],
        seconds=info["seconds"]+gold["seconds"],regular_sha=info["data_sha"],gold_sha=gold["data_sha"])
    return out,detail


def render(summary):
    lines = ["# 294 mm 多时点整场对抗", "",
       "每场从共同 36 秒局面出发，36、60、90 秒根据实际局部历史更新动作。"
       "每次主动干预的速度避碰持续 9.6 秒。所有方案在 102、105、111 秒用同一个 whole294 终盘控制器，"
       "对各自已走过的局面重新计算。每域 24 阵，每阵含双边和 12 种对手。",
       "", "外部八种对手常规平局共用同阵同色的 PPO 金棋，金棋仍平计零胜、半积分。"
       "内部四种对手只计常规赛。整场警报含实际进入金棋后的撞击、持续顶压和重置。"
       "三个方案各轮换复现八阵，重复支不计作样本。", "",
       "|范围|方案|胜 / 平 / 负|胜率|警报局|相对原打法|97.5% 区间|新增 / 消除警报|",
       "|---|---|---:|---:|---:|---:|---:|---:|"]
    titles = {"whole":"原打法","early_tree":"干预树","anticipate":"预测网络"}
    for group,title in (("primary","外部两域"),("fixed","固定"),("noise","扰动"),
                        ("regulation","外部常规"),("selfplay","内部常规")):
        table_ = summary[group]
        for k,r in table_["arms"].items():
            c = table_["contrast"].get(k)
            gain,bounds,alerts = ("—",)*3
            if c:
                lo,hi = c["ci975"]
                gain,bounds,alerts = f"{c['gain']:+.2%}",f"[{lo:+.2%}, {hi:+.2%}]",f"{c['new']} / {c['cleared']}"
            lines.append(f"|{title}|{titles[k]}|{r['win']} / {r['tie']} / {r['loss']}|{r['rate']:.2%}|"
                         f"{r['alerts']}|{gain}|{bounds}|{alerts}|")
    lines += ["","主比较仅用两域所有分支均健康的外部对局，每个域整阵分层重采样 16384 次。"
      "两个候选对原打法采用 Bonferroni 双侧 97.5% 区间，区间下界为正、警报局不增、"
      "重放一致均满足才达到预先设定的晋级条件。其余分组均为描述性对比。",
      "", "## 核验", ""]
    for tag,proof in summary["proof"].items():
        lines.append(f"- {tag} 常规支有效 {proof['valid']} / {proof['regulation']}，"
            f"逐拍复现 {proof['verified']} 组，双方均无效 {proof['invalid_both']} 组。"
            f"金棋无效 {proof['gold_invalid']} 局。")
    for k,v in summary["promote"].items():
        lines.append(f"- {titles[k]}{'达到' if v else '未达到'}晋级条件。")
    return "\n".join(lines)+"\n"


def main():
    require(read(SEAL)==seal(),"changed protocol")
    if (OUT/"summary.json").exists():
        raise FileExistsError("review completed")
    groups,proof = {},{}
    for tag in SETS:
        groups[tag],proof[tag] = archive(tag)
    rows = list(groups.values())
    result = dict(protocol=digest(SEAL),proof=proof,primary=table(rows),
       selfplay=table(rows,False,True),regulation=table(rows,True,True),
       paired={ARMS[k]:table(rows,pair=k) for k in (1,2)},
       **{k:table([v]) for k,v in groups.items()})
    result["promote"] = {k:v["ci975"][0]>0 and v["new"]<=v["cleared"]
        for k,v in result["primary"]["contrast"].items()}
    (OUT/"review.md").write_text(render(result),"utf8")
    save(OUT/"summary.json",result)
    print("primary",result["primary"],"promote",result["promote"],flush=True)


if __name__=="__main__":
    main()
