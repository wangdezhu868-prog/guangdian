"""Post-hoc attribution from the four deployment arrays only. NumPy + stdlib."""
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent/"results/finish294/deployment"
ROLES = ("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
CTRL = ("原策略","早盘树","首版 GRU")
REQ = ("续","攻","诱","逼","换")
PHASE = ("基础","示意","拉开","逼回","换翼","直攻","兑现","回撤","守门","掩护")
SLOTS = (0,160,360)


def route(x):
    # Equivalent frozen CART leaves, documented in the controller card.
    # The archive omits the selected ID. Reject uncertain rounding near cuts.
    z = np.column_stack((x[:,-1,37],x[:,-1,3]-x[:,0,3],
                         x[:,:,12].mean(1,dtype=float),x[:,:,44].std(1,dtype=float))).astype("f")
    thresholds = np.array([.00375,-.3557597,.35525666,.04118705])
    if (np.abs(z-thresholds)<1.e-7).any():
        raise ValueError("ambiguous rounded split")
    a,b,c,d = (z<=thresholds).T
    return np.where(x[:,-1,6]>.5,np.where(a&b,1,np.where(~a&~c&d,2,0)),0)


def extract(tag):
    with np.load(ROOT/tag/"play.npz",allow_pickle=False) as f,np.load(ROOT/tag/"gold.npz",allow_pickle=False) as g:
        n = len(g["valid"])
        assert n==384
        side,role,board = [f[k][:n] for k in ("side","role","board")]
        np.testing.assert_array_equal(board+800000,g["board"])
        w = f["regular"][:n]
        live = f["valid"][:n].all(1)&((w!=-1).all(1)|g["valid"].astype(bool))
        r = np.flatnonzero(live)
        x = f["x"][:n,:,0]
        assert (x[r]==x[r,:1]).all()
        ctl = route(x[:,0])
        act = f["action"][:n,1,:3]
        assert not f["action"][r,0,:3].any()
        assert not act[r][ctl[r]==0].any()
        np.testing.assert_array_equal(act[r],f["proposed"][r,1,:,1])
        score = f["score"][:n,:2]
        sc = score[:,:,0]-score[:,:,1]
        np.testing.assert_array_equal(w[r,:2],np.where(sc[r]==0,-1,np.where(sc[r]>0,side[r,None],1-side[r,None])))
        gold = g["winner"]
        gw = gold==side
        tie = sc==0
        reg = sc>0
        won = reg|(tie&gw[:,None])
        warn = f["risk"][:n,:2].sum(-1)
        extra = g["foul_counts"][np.arange(n),side].sum(-1)
        total = warn+tie*extra[:,None]
        y = f["y"][:n,:2]
        start = f["origin"][:n]
        out = []
        for i in r:
            seq = act[i]
            dw = int(won[i,1])-int(won[i,0])
            dr = int(reg[i,1])-int(reg[i,0])
            dg = int(gw[i])*(int(tie[i,1])-int(tie[i,0]))
            assert dw==dr+dg
            rec = dict(group=tag,board=int(board[i]),side=int(side[i]),role=ROLES[role[i]],
                ctl=int(ctl[i]),seq=seq.tolist(),dw=dw,reg=dr,gold=dg,won=won[i].tolist(),
                alerts=total[i].tolist(),warning=warn[i].tolist(),entered=tie[i].tolist(),
                result=[f"{a}∶{b}"+("" if a!=b else "金未决" if gold[i]<0 else "金胜" if gw[i] else "金负")
                        for a,b in score[i]])
            if dw:
                assert seq.any() and ctl[i]!=0
                j = np.flatnonzero(seq)[0]
                t = SLOTS[j]
                assert np.array_equal(y[i,0,:t],y[i,1,:t])
                path = y[i,1,t:t+64]
                stages = path[:,13].astype(int)
                rec["phase"] = "→".join(PHASE[a] for a in stages[np.r_[True,np.diff(stages)!=0]])
                p0 = y[i,1,t-1,7:9] if t else start[i,7:9]
                rec["dx"] = int(round(float(path[19,7]-p0[0])*1000))
                rec["time"] = (36,60,90)[j]
                net = y[i,:,t+63,2]-y[i,:,t+63,3]
                rec["short"] = int(net[1]-net[0])
                rec["request"] = int(seq[j])
            out.append(rec)
    return out


def render(rows):
    changes = sorted([v for v in rows if v["dw"]],key=lambda v:(-v["dw"],v["board"],v["role"],v["side"]))
    assert len(rows)==764 and Counter(r["dw"] for r in changes)=={1:15,-1:4}
    assert [sum(r["won"][j] for r in rows) for j in (0,1)]==[420,431]
    assert [sum(r["alerts"][j]>0 for r in rows) for j in (0,1)]==[188,184]
    assert sum(r["reg"] for r in rows)==2 and sum(r["gold"] for r in rows)==9
    def count(rs,k):
        return sum(v["dw"]==k for v in rs)
    def alert_count(rs):
        return [sum(v["alerts"][j]>0 for v in rs) for j in (0,1)]
    items = ["# 36 秒选路后的 19 个胜负变化","",
      "在两域 764 个共同有效的外部起点中，原策略 420 胜，CART 431 胜。"
      "下表把未胜变胜记作翻胜，胜变未胜记作丢胜。对手、红白和棋阵一一配对。"
      "同阵不同对手不是独立棋阵。这是既有整场结果的事后解读。","",
      "|36 秒锁定|起点|实际请求过|翻胜|丢胜|常规胜场差|金棋净贡献|警报局 原→选|",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,name in enumerate(CTRL):
        sub = [v for v in rows if v["ctl"]==k]
        a,b = alert_count(sub)
        items.append(f"|{name}|{len(sub)}|{sum(any(v['seq']) for v in sub)}|{count(sub,1)}|{count(sub,-1)}|"
            f"{sum(v['reg'] for v in sub):+d}|{sum(v['gold'] for v in sub):+d}|{a}→{b}|")
    items += ["","常规胜场净增 2 场。由于需要加赛的局面改变，按该起点实际 PPO 金棋结果再净增 9 胜。"
      "警报局从 188 降至 184，包含实际进入金棋后的警报。"
      "同一局可以触发多次警报，下表的警报数是累计次数。","",
      "## 每个变化起点","",
      "三字依次对应 36、60、90 秒的请求。续为交还当前反馈控制，攻为直攻，诱为诱离，"
      "逼为逼回后照原计划，换为识别回撤后尝试换翼。请求可能被立即改写。真实阶段列只跟踪"
      "首次非零请求后的 9.6 秒，位移为同一次请求后 3 秒本车沿场地长轴的实测净位移，"
      "正数朝对方门。短差是该请求后 9.6 秒，两支场上净分之差。"
      "终分用本车在前的静止结算分，常规平局另列实际金棋结果。","",
      "|结果|棋阵 / 本车 / 对手|控制器|请求|首次及真实阶段|3 秒位移 mm|短差|原策略→选路|预警 原→选|",
      "|---|---|---|---|---|---:|---:|---|---:|"]
    for r in changes:
        a,b = r["result"]
        w,u = r["alerts"]
        items.append(f"|{'翻胜' if r['dw']>0 else '丢胜'}|{r['board']} / {'红白'[r['side']]} / {r['role']}|"
           f"{CTRL[r['ctl']]}|{''.join(REQ[j] for j in r['seq'])}|{r['time']} 秒 {r['phase']}|"
           f"{r['dx']:+d}|{r['short']:+d}|{a} → {b}|{w} → {u}|")
    items += ["","## 解读边界",""]
    for sign,word in ((1,"翻胜"),(-1,"丢胜")):
        part = [r for r in changes if r["dw"]==sign]
        items.append(f"- {len(part)} 个{word}来自 {len(set(r['board'] for r in part))} 个棋阵。"
            f"其中 {sum(r['gold']==sign for r in part)} 个胜负变化由金棋净贡献解释，"
            f"首次非零请求后 9.6 秒净分差为正、零、负分别有 "
            f"{sum(r['short']>0 for r in part)}、{sum(r['short']==0 for r in part)}、{sum(r['short']<0 for r in part)} 个。")
    items += ["","棋阵 5301 开头为固定物理，5302 为扰动。控制器编号由冻结 CART 的等价分裂条件"
        "在 36 秒局部观测上恢复。请求、实际阶段和位移均取自该支原始日志。换翼请求并不保证车辆"
        "实际换翼，位移也可能包含避碰、推挤。后续重规划和终盘决策都影响最终结果，不能把胜负变化"
        "单独归给第一步，更不能由此认定对手被诱骗。"]
    return "\n".join(items)+"\n"


if __name__=="__main__":
    rows = extract("fixed")+extract("noise")
    content = render(rows)
    file = ROOT/"cases.md"
    if file.exists():
        if file.read_text("utf8")!=content:
            raise ValueError("existing cases differ")
    else:
        with file.open("x",encoding="utf8") as f:
            f.write(content)
    print("checked",len(rows),file)
