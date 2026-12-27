"""Descriptive paired actuator responses. Nothing in this file changes decisions or trial membership."""
import csv
import numpy as np
from strategy_v2.stable294_gold import N,OUT,SETS,ARMS,load,digest,put,check

OFFSETS=(0,1,2,4,6,8,12,16)


def compare(commands,active,route):
    r=np.arange(len(route))[:,None]
    t=route[:,None]+np.array(OFFSETS)[None,:]
    live=active[0][r,t]&active[1][r,t]&(route[:,None]>0)
    c=np.stack([x[r,t] for x in commands])
    vx,vy=c[...,0],c[...,1]
    heading=np.where(vx*vx+vy*vy<.01,0,np.where(np.abs(vx)>=np.abs(vy),np.where(vx<0,1,2),np.where(vy<0,3,4)))
    shift=heading[0]!=heading[1]
    speed=np.linalg.norm(c[0]-c[1],axis=-1)>.05
    check(not (live[:,0]&speed[:,0,1]).any(),"Contemporaneous response")
    return np.stack([live,live&shift[:,:,0],live&shift[:,:,1],live&speed[:,:,0],live&speed[:,:,1]],2)


def process(folder=OUT):
    original=load(folder/"verified.json")
    for name,d in original["files"].items():
        check(digest(folder/name)==d,"Report mismatch")
    report=load(folder/"report.json")
    with (folder/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    val=lambda k:np.array([int(r[k]) for r in rows])
    route=val("route")
    paths=[]
    for d,tag in enumerate(SETS):
        commands=[]
        active=[]
        for arm in ARMS:
            path=folder/(tag+"_"+arm+".npz")
            check(digest(path)==report["archive"][tag][arm]["raw"],"Raw digest")
            with np.load(path,allow_pickle=False) as z:
                commands.append(z["cmd"])
                active.append(z["active"])
        paths.append(compare(commands,active,route[d*N:(d+1)*N]))
    both=np.concatenate(paths)
    delta=val("vision_win")-val("ppo_win")
    yes=(val("vision_valid")&val("ppo_valid")&(route>0)).astype(bool)
    scopes=dict(gold=yes,whole=yes&(val("whole_draw")==1),safe_net=yes&(val("safe_net_draw")==1))
    data={}
    for key,k in scopes.items():
        check(k.sum()==sum(report["timing"][key][t]["n"] for t in ("20","24")),"Timing disagreement")
        out={}
        for name,m in (("all",k),("gain",k&(delta>0)),("loss",k&(delta<0)),("early",k&(route==20)),("late",k&(route==24))):
            z=both[m].sum(0)
            check(z[0,0]==m.sum(),"Missing active start")
            out[name]=[dict(tick=t,live=int(live),own_axis=int(own),other_axis=int(other),own_velocity=int(v),other_velocity=int(w))
                for t,(live,own,other,v,w) in zip(OFFSETS,z)]
        data[key]=out
    text="""# 平局换线后，对手的速度指令有没有改变

[主报告](report.md) · [分时数据](reactions.json) · [同局对照](review.html)

以实际换线时刻对齐，比较原 PPO 和 G17 从同一起点实际展开的两条路径。速度低于 0.10 m/s 计停，其他分为 ±X、±Y 四个主方向。速度向量差严格超过 0.05 m/s 另计。以下指标仅在两条轨迹都未终局时比较，不含保持原路的起点。

| 场景 | 介入后秒数 | 两条路径均有效 | 本车方向不同 | 对手方向不同 | 对手速度差超过 50 mm/s |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for key,label in (("whole","whole 平局"),("safe_net","safe_net 平局"),("gold","全部金球")):
        for q in data[key]["all"]:
            text+=f"| {label} | {q['tick']*.15:.2f} | {q['live']} | {q['own_axis']} | {q['other_axis']} | {q['other_velocity']} |\n"
    text+="\n## 介入后 0.60 秒的分组复盘\n\n| 场景 | 救回局对手改方向 / 存活 | 失胜局对手改方向 / 存活 | 早改 | 晚改 |\n| --- | ---: | ---: | ---: | ---: |\n"
    for k in scopes:
        cols=[]
        for name in ("gain","loss","early","late"):
            q=data[k][name][OFFSETS.index(4)]
            cols.append(f"{q['other_axis']} / {q['live']}" if q["live"] else "无样本")
        text+="| "+k+" | "+" | ".join(cols)+" |\n"
    text+="""
对手的控制指令只用于离线验证。介入可以改变相对位置、可用路线、碰撞、终局时间和对手后续动作。方向不同并不直接证明意图变化或有意识回防。按是否获胜、换线早晚、双方是否仍有效作条件分组都存在选择效应。whole 和 safe_net 共享的平局不得视作两批独立试验。
"""
    put(folder/"reactions.json",data)
    put(folder/"reactions.md",text.encode("utf8"))
    return data


if __name__=="__main__":
    print(process()["whole"]["all"])
