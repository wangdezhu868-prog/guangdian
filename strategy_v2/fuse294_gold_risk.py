"""CPU-only post-hoc incident review. No replay, retraining or policy selection."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent / "results/fuse294_gold"
STAMP = "64411a4e4f31056fed3b8796f6e4eb91a92061ef8e203a7c7d298ac13037d635"
ROLES = ("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
CTRL = ("raid","br3","ppo","raid","br2","raid","br2","br2")
N = 1536


def sha(p):
    h = hashlib.sha256()
    with (ROOT / p).open("rb") as f:
        for c in iter(lambda:f.read(1 << 20),b""):
            h.update(c)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads((ROOT / p).read_text("utf-8"))


def when(q, req, skill, delay, params, side, count):
    """Referee examines states at k+1, using output of request k (possibly delayed).
    Only called for scored games with no deadlock teleport. No qvel recorded.
    Return an envelope for first alert, not a velocity inferred from finite differences.
    """
    nr, npin, dead = map(int,count)
    require(not dead and nr+npin>0, "Requires positive risk with no deadlock")
    vmax, lat = params[1:3]
    u = req[:,0].copy()
    u[:,1] = np.clip(u[:,1],-vmax*lat,vmax*lat)
    u *= np.minimum(1.,vmax / np.maximum(1.e-8,np.linalg.norm(u,axis=1,keepdims=True)))
    gap = (q[1:,2:4]-q[1:,:2]) * (1-2*side)
    now = np.arange(1,len(q))
    pending = now - 1 - delay
    velocity = np.where((pending>=0)[:,None],u[pending],0.)
    proj = (gap*velocity).sum(1) / np.maximum(1.e-5,np.linalg.norm(gap,axis=1))
    near = (np.abs(gap)<=.315).all(1)
    possible = list(now[near & (proj>.30)])
    pins = []
    run = 0
    for t, eligible in zip(now, near & (proj>.12)):
        run = run+1 if eligible else 0
        if run == 4:
            pins.append(t)
            run = 0
    require(len(pins)==npin and len(possible)>=nr, "Incomplete reconstructed events")
    bounds = []
    if nr:
        # At least nr of these possible ticks must have passed the unknown velocity test.
        bounds.append((possible[0],possible[-nr]))
    if pins:
        bounds.append((pins[0],pins[0]))
    lo,hi = np.min(bounds,axis=0)
    acts = set(int(skill[t-1-delay,0]) for t in possible+pins if lo<=t<=hi)
    return dict(lo=int(lo),hi=int(hi),pins=pins,acts=acts,possible=possible)


def load():
    require(sha("verified.json")==STAMP, "Wrong run")
    for name,h in read("verified.json")["files"].items():
        require(sha(name)==h,name)
    view = read("view.json")
    require(sha("review.html")==view["file"] and view["verified"]==STAMP
            and sha("template.html")==view["template"],"Replay provenance")
    archive = read("report.json")
    with (ROOT/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = [{k:float(v) if k.endswith("_time") else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    valid = [r for r in rows if r["whole_valid"]]
    draws = [r for r in valid if r["whole_draw"]]
    require((len(rows),len(valid),len(draws))==(3072,3059,1180),"Coverage")
    # Mirrors the stable JS sort on the default whole / all screen.
    draws.sort(key=lambda r:(r["ppo_win"]-r["g18_win"],-r["route"]))
    before,after=(ROOT/"template.html").read_text("utf-8").split("__REPLAY__")
    text=(ROOT/"review.html").read_text("utf-8")
    require(text.startswith(before) and text.endswith(after),"Replay template")
    db=json.loads(text[len(before):-len(after)])
    picked=[v for v in db["rows"] if v["whole"]["valid"] and v["whole"]["draw"]]
    picked.sort(key=lambda v:((v["ppo"][0]==0)-(v["g18"][0]==0),-v["action"]))
    require(len(picked)==len(draws) and not db["test"],"Official replay length")
    for i,(r,v) in enumerate(zip(draws,picked),1):
        require((r["gold_board"],ROLES[r["role"]],r["side"],r["route"])==
                (v["board"],v["role"],v["side"],v["action"]),"Replay number "+str(i))
        r["idx"]=i
    for r in valid:
        for arm in ("g18","ppo"):
            require(r["whole_"+arm+"_alert"]==bool(r["whole_warn"] or r["whole_draw"] and r[arm+"_alert"]),"Score link")
        r["full_delta"]=r["whole_g18_alert"]-r["whole_ppo_alert"]
        r["gold_delta"]=r["g18_alert"]-r["ppo_alert"]
    changes = [r for r in valid if r["full_delta"]]
    require(all("idx" in r and not r["whole_warn"] and r["route"]==20 and r["side"]==0 for r in changes),"Cohort")
    for j,domain in enumerate(("fixed","noise")):
        part = rows[j*N:(j+1)*N]
        for arm in ("g18","ppo"):
            p = domain+"_"+arm+".npz"
            require(sha(p)==archive["proof"][domain][arm]["digest"],"Changed "+p)
            with np.load(ROOT/p,allow_pickle=False) as z:
                side = z["side"]
                counts = z["foul_counts"][np.arange(N),side]
                for raw,key in (("board","gold_board"),("role","role"),("side","side"),("gold_time",arm+"_time"),("winner",arm+"_winner")):
                    require(np.array_equal(z[raw],[r[key] for r in part]),"Key "+key)
                require(np.array_equal(counts.sum(1),[r[arm+"_warn"] for r in part]),"Warning totals")
                if arm=="g18":
                    require(np.array_equal(z["route"],[r["route"] for r in part]),"Route")
                    for r,e in zip(part,z["expected"]):
                        r["pred"]=float(e[1])
                # Preserve native float32 and distinguish identical outcomes from identical trajectories.
                idx = [i for i,r in enumerate(part) if r.get("full_delta")]
                data = {k:z[k][idx] for k in ("qpos","cmd","skill","delay","params","active","settled_q","foul_counts")}
                for a,i in enumerate(idx):
                    r = part[i]
                    h = hashlib.sha256()
                    for key in ("qpos","cmd","settled_q","foul_counts"):
                        h.update(data[key][a].tobytes())
                    r[arm+"_hash"]=h.digest()
                    r[arm+"_first"]=tuple(map(int,data["skill"][a,20]))
                    r[arm+"_cmd"]=data["cmd"][a,data["active"][a]].copy()
                    if not r[arm+"_alert"]:
                        continue
                    m = data["active"][a]
                    require(0<r[arm+"_time"]<60 and m.sum()==np.ceil(r[arm+"_time"]/.15-.001)
                            and np.all(m[:-1]>=m[1:]),"Scored before terminal")
                    r["counts"]=tuple(map(int,counts[i]))
                    r["event"]=when(data["qpos"][a,m], data["cmd"][a,m], data["skill"][a,m],
                                    int(data["delay"][a]),data["params"][a],r["side"],r["counts"])
                    require(r["event"]["lo"]>r["route"] and r["event"]["hi"]*.15 < r[arm+"_time"],"Time order")
    for r in changes:
        require(r["g18_first"][0]==10 and r["g18_first"][1]==r["ppo_first"][1],"Switch")
        n=min(len(r[k+"_cmd"]) for k in ("ppo","g18"))
        delta=(r["g18_cmd"][:n]!=r["ppo_cmd"][:n]).any(2)
        r["own"]=int(np.flatnonzero(delta[:,0])[0])
        r["other"]=int(np.flatnonzero(delta[:,1])[0]) if delta[:,1].any() else None
        require(r["own"]>=20 and r["own"]<r["event"]["lo"] and (r["other"] is None or r["other"]>20),"Commands")
    return valid,draws,changes


def counts(v,field):
    c=Counter(r[field] for r in v)
    return c[1],c[-1]


def sec(t):
    return f"{t*.15:.2f}"


def audit(valid,draws,changes):
    new=[r for r in changes if r["full_delta"]==1]
    old=[r for r in changes if r["full_delta"]==-1]
    switched=[r for r in draws if r["route"]]
    need=[r for r in switched if r["route"]==20]
    require(counts(changes,"full_delta")== (16,1) and len(need)==148 and len(switched)==157,"Main flags")
    by_type=Counter(tuple(int(i>0) for i in r["counts"]) for r in new)
    require(by_type=={(1,1,0):11,(1,0,0):3,(0,1,0):2},"Flag type")
    total=np.sum([r["counts"] for r in new],axis=0)
    new.sort(key=lambda r:(r["gold_board"],r["idx"]))
    groups={(r["gold_board"],CTRL[r["role"]],r["side"]) for r in new}
    physical={(r["ppo_hash"],r["g18_hash"]) for r in new}
    gpaths={r["g18_hash"] for r in new}
    require(len(groups)==11 and len(set(r["gold_board"] for r in new))==6,"Repeated cases")
    outcome=Counter((r["ppo_win"],r["g18_win"]) for r in new)
    require(outcome=={(0,1):10,(1,0):3,(1,1):3} and old[0]["ppo_win"]==1 and old[0]["g18_win"]==0,"Outcomes")
    require(all(r["ppo_winner"]>=0 and r["g18_winner"]>=0 for r in changes),"Unresolved score")
    early=[r for r in new if r["event"]["hi"]<=36]
    require(len(early)==11 and all(r["event"]["acts"]=={10} for r in early),"Initial skill")
    require(total.tolist()==[43,18,0] and sum(r["noise"] for r in new)==3,"Counts by class and domain")
    require(draws[11]["event"]["pins"]==[36,40] and draws[11]["gold_board"]==38900012,"Replay 12")
    require(draws[61]["event"]["pins"]==[35] and draws[61]["event"]["possible"]==list(range(32,39))
            and draws[61]["counts"][0]==7 and draws[61]["gold_board"]==38900052,"Replay 62")
    require(old[0]["idx"]==1155 and old[0]["event"]["lo"]==old[0]["event"]["hi"]==65,"Replay 1155")
    print("Replay numbers checked",len(draws),"New, removed, event counts, keys, physical pairs, G18 traces",
          len(new),len(old),total,len(groups),len(physical),len(gpaths))
    return new,old,switched,physical,gpaths


def write(valid,draws,changes):
    new,old,switched,physical,gpaths=audit(valid,draws,changes)
    require(all(r["own"]==20 and r["other"] is not None and r["other"]<r["event"]["lo"] for r in changes),"Command timing")
    require(Counter(r["ppo_first"][0] for r in new)=={0:13,10:3},"Skill start")
    require(counts(draws,"gold_delta")== (21,6) and sum(r["pred"]<0 for r in new)==15,"Risk head")
    require(all(not r["event"]["acts"]-{10} for r in new if r["event"]["hi"]!=83),"Skill attribution")
    require(sum(r["event"]["acts"]=={0} for r in new)==2,"Delayed risks")
    require((len(physical),len(gpaths))==(10,8),"Trajectory grouping")
    expected=100*np.mean([r["pred"] for r in switched])
    observed=100*np.mean([r["gold_delta"] for r in switched])
    s=f"""# G18 整场新增预警复核

**固定 whole 的 3,059 局中，16 局新增预警，1 局解除。新增集中在 6 个金球棋阵，其中 3 阵贡献了 11 局，全部在金球第 5.40 秒或之前首次触发。** 换线会影响抢先得分和两车接近的时机。现有预测器低估了这批换线的风险，保留原 PPO。下文是锁定测试后的诊断，未据此选阈值或修改胜负。

[主报告](report.md) · [逐局配对](pairs.csv) · [离线回放](review.html) · [复算脚本](../../fuse294_gold_risk.py)

## 如何复盘

打开回放后点“重置筛选”，保留 whole 和全部配对。起点编号按默认 1,180 局排序，切换筛选会重新编号。两车速度指令、位置、棋子和终局可对照。页面只展示决策前后离散帧和终局，下列 17 局最晚中间帧为 5.40 秒。远期事件查下表。

- **第 12 局，38900012，ppo，红。** 3.00 秒改线，4.20 秒对手指令开始与原路径不同，4.95 至 5.40 秒之间首次预警。5.40 秒出现持续顶推标记，6.00 秒又一次。我方 7.03 秒先得分，原 PPO 由对手在 7.68 秒先得分。该阵 5 个整场入口全部救回，也全部新增预警。
- **第 62 局，38900052，br3，红。** 两条路径都赢。G18 在 4.80 至 5.70 秒连续 7 拍触发冲撞预警，5.25 秒还出现一次持续顶推，6.47 秒进球。原 PPO 无预警，7.74 秒进球。此阵 3 个入口的 G18 物理轨迹一致。

## 预警与赛果

新增 16 局均执红，标准物理 13 局、扰动物理 3 局。全部在 3.00 秒请求 gold_blitz 并立刻改变本车指令。13 局从原 PPO 的横推技能切换，另 3 局原 PPO 也选了 gold_blitz，但实际指令不同。14 局首次标记对应金球冲刺技能，另 2 局首次标记已是横推技能，距改线超过 9 秒。

| 新增预警类型 | 局数 | 救回 | 两边均胜 | 丢掉胜局 |
|---|---:|---:|---:|---:|
"""
    for kind,name in (((1,1),"冲撞和持续顶推"),((1,0),"仅冲撞"),((0,1),"仅持续顶推")):
        group=[r for r in new if tuple(int(v>0) for v in r["counts"][:2])==kind]
        out=Counter((r["ppo_win"],r["g18_win"]) for r in group)
        s+=f'| {name} | {len(group)} | {out[0,1]} | {out[1,1]} | {out[1,0]} |\n'
    s+=f"""| 合计 | 16 | 10 | 3 | 3 |

原始计数共 43 次冲撞、18 次持续顶推、0 次僵持复位，同一局可能多次连续触发。较早的 11 局中 8 局救回、3 局仍赢。其余 5 局首次标记在 6.90 秒、12.45 秒或 38.10 秒。所有新增标记均早于 G18 首球。对手指令在首次标记前均已与 PPO 对照不同，只能说明仿真路径分叉，无法仅凭此认定对手主观意图或冲撞导致得分。

**解除预警的唯一整场是第 1155 局，38900069，buzzer，红。** 原 PPO 在 9.75 秒触发一次冲撞预警，11.70 秒先得分。G18 路径中对手在 7.245 秒已先得分，本局提前结束。原预警时间晚于新终局，不能断言 G18 成功避撞。

### 为什么整场看起来只有红方有变化

| 阶段 | 平局数 | 金球预警新增 / 解除 | 整场预警新增 / 解除 | 救回 / 丢胜 |
|---|---:|---:|---:|---:|
"""
    for tick,color,name in ((20,0,"3.00 秒执红"),(20,1,"3.00 秒执白"),(24,None,"3.60 秒双方"),(0,None,"没有执行干预")):
        g=[r for r in draws if r["route"]==tick and color in (None,r["side"])]
        a,b=counts(g,"gold_delta")
        c,d=counts(g,"full_delta")
        s+=f'| {name} | {len(g)} | {a} / {b} | {c} / {d} | {sum(r["g18_win"]>r["ppo_win"] for r in g)} / {sum(r["g18_win"]<r["ppo_win"] for r in g)} |\n'
    s+=f"""
实际 1,180 平局中，单看金球新增 21、解除 6。两边各 5 局因常规赛已经有我方预警，无论金球结果如何都算整场有风险，故整场新增 16、解除 1。白方本身也有风险变化。9 局晚换线不足以证明该时机更安全。

按同一金球阵、执色和同一控制器合并，16 局剩 11 组。raid、buzzer、shadow 共用一套金球规则，br2、defender、mirror 共用 BR2。再按逐拍位置、双方指令、终局位置和预警计数逐字节分组，只有 {len(physical)} 种 PPO 与 G18 成对轨迹，单看 G18 有 {len(gpaths)} 种。它们重复进入主报告是因为常规对手不同。这里不改变整场权重，也不视为 16 个独立复现。

**对风险头的检查**　157 局实际干预中，换线前模型预计金球预警率平均变化 {expected:+.2f} 个百分点，实测 {observed:+.2f} 个百分点。16 个新增整场预警中有 15 局的预测方向为下降。预测量是两条金球路径预警率之差，不能当作绝对碰撞概率。风险样本集中且重复，后续应在新阵上独立验证接近速度和持续顶推预警。

## 逐局核验

以下时间均为金球开局后的秒数。“对手分叉”取两路径都未结束时，对手二维速度请求第一次有任一分量不相等的拍次。预警列取带预警的那条路径，前 16 行为 G18，最后一行为原 PPO。模型列是干预前预测的金球预警率差，单位为百分点。

| 回放 | 金球阵 | 常规对手 | 对手分叉 | 首次预警范围 | 冲撞 / 顶推次数 | PPO 先得分方与时间 | G18 先得分方与时间 | 模型 |
|---:|---:|---|---:|---|---:|---|---|---:|
"""
    for r in new+old:
        e=r["event"]
        first=sec(e["lo"])+("–"+sec(e["hi"]) if e["hi"]!=e["lo"] else "")
        goal=lambda k:("我" if r[k+"_win"] else "对")+f' {r[k+"_time"]:.3f}'
        s+=f'| {r["idx"]} | {r["gold_board"]} | {ROLES[r["role"]]} | {sec(r["other"])} | {first} | {r["counts"][0]} / {r["counts"][1]} | {goal("ppo")} | {goal("g18")} | {100*r["pred"]:+.2f} |\n'
    s+="""
### 复算边界

依据 [arena_v2.py](../../arena_v2.py) 的 _limit_and_delay_cmd 和 _referee_v2，先验封存结果和原始轨迹哈希，复原横向限速、总限速、逐局一拍延迟及 150 毫秒末的双车相对位置。首球所在拍先结束，不再触发预警。17 局带预警路径均已进球，无僵持复位。以下是仿真启发式标记，未核实为现场裁判认定的犯规。

- 两车中心横纵差均不超过 315 毫米，指向对车的命令分量超过 0.12 米每秒，连续四拍记一次持续顶推并重新累计。17 局复算次数全部吻合。
- 冲撞还要求命令投影超过 0.30、瞬时实际速度投影超过 0.22 米每秒。原始归档只有位置和命令，未保存瞬时速度。保留所有满足距离和命令的候选拍，若实际冲撞次数为 k，首次冲撞最早在第一候选，最晚在倒数第 k 个候选。再与首次持续顶推取较早时间。单一时间表示范围已收窄到同一拍，区间内不推断具体哪一拍发生。

在项目根目录用 Python 和 NumPy 运行 """
    s+=chr(96)+"python -B -m strategy_v2.fuse294_gold_risk"+chr(96)+"。只读原始数据和已验收结果，仅重建本页。\n"
    (ROOT/"risk.md").write_text(s,encoding="utf-8")


if __name__=="__main__":
    write(*load())
