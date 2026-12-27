"""Distinguish command class from a change in the rival's logged executor skill."""
from strategy_v2.g19_run import OUT,load,TAGS,KEEP,put,read,sha
from strategy_v2.g19_data import targets
from collections import Counter
import numpy as np
def build():
    events=[]
    for tag in TAGS:
        a,b=(load(tag,k,False) for k in ("00","model"))
        choices=b["action"]
        for i in np.flatnonzero(choices.any(1)):
            side=int(a["side"][i])
            assert (choices[i]>0).sum()==1
            j=int(choices[i,0]==0);t=(24,32)[j]
            x,y=(targets(g,t)[i] for g in (a,b))
            live=a["active"][i,t:t+9]&b["active"][i,t:t+9]
            skills=[g["skill"][i,t:t+9,1] for g in (a,b)]
            changed=np.flatnonzero(live&(skills[0]!=skills[1]))
            assert not len(changed) or changed[0]>0
            switched=(x!=y)&(x<5)&(y<5)
            def result(g):
                v=g["winner"][i]
                return "平" if v<0 else "胜" if v==side else "负"
            def dirs(keys):return "".join("停我敌↑↓终"[k] for k in keys)
            times=["%.2f"%g["gold_time"][i] if g["gold_time"][i]>0 else "—" for g in (a,b)]
            events.append(dict(board=int(a["board"][i]),role=KEEP[int(a["role"][i])],side="红白"[side],plan="".join(map(str,choices[i])),
               dirs=[dirs(x),dirs(y)],direction=bool(switched.any()),skill=bool(len(changed)),
               delta="—" if len(changed)==0 else "%.2f s   %d→%d"%(changed[0]*.15,skills[0][changed[0]],skills[1][changed[0]]),
               outcome=[result(a),result(b)],times=times,
               gain=int(b["winner"][i]==side)-int(a["winner"][i]==side)))
    assert len(events)==len(read(OUT/"diagnostic.json")["events"])
    events.sort(key=lambda e:(-e["gain"],e["board"],e["side"],e["role"]))
    rows=["# 对手改向和技能变化分开看","",
        "列出留出组中 G19 相比 G18 实际改动指令的所有起点。每一格左侧是 G18，右侧是同一起点的 G19。只有仿真复盘能看到对手指令和执行技能。预测时读不到这些标签。","",
        "20 在 3.60 秒开始横让，01 和 02 分别在 4.80 秒开始降速、横让。方向码依次为介入后 0.60、1.20 秒。停、我、敌、↑、↓、终分别代表低速、向我门一侧、向对方门一侧、场地 y 减小、场地 y 增大、已结束。改向只统计两个分支均未结束的同一时点。技能栏给出介入后至 1.20 秒共同存活期间，执行器首次技能编号不同的时刻与编号。横线代表没有观察到不同。未记录目标子状态和主观意图。","",
        "|方案|起点|不同棋阵|改向|技能不同|两者兼有|仅改向|仅技能不同|净增胜局|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("20","01","02","全部"):
        e=[u for u in events if u["plan"]==k or k=="全部"]
        s=Counter((v["direction"],v["skill"]) for v in e)
        values=[k,len(e),len({v["board"] for v in e}),s[1,1]+s[1,0],s[1,1]+s[0,1],s[1,1],s[1,0],s[0,1],sum(v["gain"] for v in e)]
        rows.append("|"+"|".join(map(str,values))+"|")
        print(values)
    rows+=["","|棋阵|我方|对手|方案|两拍方向|技能首次不同|结果|金球时间 s|",
          "|---:|---|---|---|---|---|---|---|"]
    for e in events:
        values=[e[k] for k in ("board","side","role","plan")]+[" → ".join(e["dirs"]),e["delta"]," → ".join(e["outcome"])," → ".join(e["times"])]
        rows.append("|"+"|".join(map(str,values))+"|")
    wins=Counter(e["board"] for e in events if e["gain"]>0)
    losses=Counter(e["board"] for e in events if e["gain"]<0)
    print(wins,losses)
    put(OUT/"cases.json",dict(source=sha(OUT/"score.json"),events=events))
    put(OUT/"cases.md",("\n".join(rows)+"\n").encode("utf8"))
if __name__=="__main__":build()
