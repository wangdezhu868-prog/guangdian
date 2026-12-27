"""G17 offline visualization, paired reactions at the original decision time, and post-run verification."""
import argparse
import csv
import gzip
import json
import os
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys
import numpy as np
from strategy_v2.g17_run import TAGS,N,ROOT,OUT,ARMS,RIVALS_,FT,lock,read,digest,save,checked
from strategy_v2.g17_eval import batch,gather,summarize,csv_bytes
from strategy_v2.g17_check import check,report
from strategy_v2.g12_report import immutable
from strategy_v2.g15_package import write_zip
from strategy_v2.g15_review import TICKS,trace

CHUNK=48
DELAYS=(0,1,2,4,6,8,12,16)
NAMES=("3.00 秒早改","3.60 秒晚改")


def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def states(z,route):
    # Raw field commands are in m/s. Normalize only the x direction by side.
    i=np.arange(N)
    result=[]
    for offset in DELAYS:
        t=FT+4*(route==3)+offset
        active=z["active"][:,i,t]
        cmd=z["cmd"][:,i,t]
        skill=z["skills"][:,i,t]
        vx=cmd[:,:,:,0]*(1-2*z["side"])[None,:,None]
        vy=cmd[:,:,:,1]
        direction=np.where(vx*vx+vy*vy<.01,0,
                 np.where(abs(vx)>=abs(vy),np.where(vx<0,1,2),np.where(vy<0,3,4)))
        live=active[0]&active[2]
        ppo=active[0]&active[1]
        visual=active[2]&active[3]
        result.append(np.column_stack((live,live&(direction[0,:,0]!=direction[2,:,0]),
            live&(direction[0,:,1]!=direction[2,:,1]),live&(skill[0,:,1]!=skill[2,:,1]),
            ppo,ppo&(direction[0,:,1]!=direction[1,:,1]),visual,visual&(direction[2,:,1]!=direction[3,:,1]))))
    return np.stack(result,1)


def analyze(rows,root,dry,protocol):
    out=[]
    pages=[]
    for j,tag in enumerate(TAGS):
        z,_,meta=batch(tag,dry,protocol)
        group=rows[j*N:(j+1)*N]
        route=np.asarray([int(r["route"]) for r in group])
        reaction=states(z,route)
        for start in range(0,N,CHUNK):
            sequences=[]
            for i in range(start,start+CHUNK):
                r=group[i]
                if int(r["included"])==0:
                    sequences.append(None)
                    continue
                sequences.append(trace(z,i))
                y=[]
                for k in ARMS:
                    y.append([("win","loss","both","unscored").index(r[k+"_event"]),float(r[k+"_time"]),int(r[k+"_flag"])])
                cov={}
                for field in ("adv20","legal20","held20","fast20","adv24","legal24","held24","fast24"):
                    cov[field]=None if not r[field] else float(r[field])
                out.append(dict(id=j*N+i,board=int(r["board"]),domain=r["domain"],side=r["side"],
                    mirror=r["variant"],opponent=r["opponent"],route=int(r["route"]),repeat=int(r["route_repeat"]),
                    motion=int(r["motion"]),ppo=int(r["ppo_bits"]),vision=int(r["vision_bits"]),
                    same=int(r["pass_bits"]),y=y,decision=cov,react=reaction[i].astype(int).tolist() if route[i] else None))
            pages.append(b64encode(gzip.compress(compact(sequences).encode(),compresslevel=4,mtime=0)).decode("ascii"))
    return out,pages


def timing(rows):
    result={}
    for route in (0,2,3):
        use=[r for r in rows if not route or r["route"]==route]
        groups={}
        for name,sub in (("all",use),("gain",[r for r in use if r["y"][2][0]==0 and r["y"][0][0]!=0]),
                         ("loss",[r for r in use if r["y"][0][0]==0 and r["y"][2][0]!=0])):
            stats={}
            for j,t in enumerate(DELAYS):
                q=np.asarray([r["react"][j] for r in sub if r["react"]],int).reshape(-1,8).sum(0)
                stats[str(t)]=dict(zip(("active","own_axis","rival_axis","rival_skill","ppo_active","ppo_axis",
                                        "vision_active","vision_axis"),q.tolist()))
            groups[name]=stats
        result[str(route)]=groups
    return result


def diagnosis(dry,summary,z):
    p=summary["primary"]["all"]
    m=summary["repeat"]["all"]
    s=summary["stability"]
    lead=f"原 PPO 对视觉的两轮净增胜分别为 {int(p['estimate']['delta']):+d}、{int(m['estimate']['delta']):+d} 局。"
    if dry:
        lead="G16 历史轨迹的格式测试，第二条视觉轨迹是复制样例。不能当作 G17 新盲测结论。"
    txt=f"""# G17 · 换线后对方怎样反应

**{lead}** [双场地播放器](review.html) · [独立结论](report.md) · [分时数字](reactions.json)

按首次视觉的实际干预时机对齐，每局最多一次。每个时点只保留两条参照路径仍在比赛的起点。使用速度指令的主轴方向，绝对速度小于 0.10 m/s 视为停止。对手技能是仿真执行器标签，仅用于复盘，未提供给车端模型。

| 介入后秒数 | 仍在比赛 | 本车方向不同 | 对手方向不同 | 对手技能不同 | PPO 重放对手方向差 | 视觉重放对手方向差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for t in DELAYS:
        q=z["0"]["all"][str(t)]
        txt+=f"| {t*.15:.2f} | {q['active']} | {q['own_axis']} | {q['rival_axis']} | {q['rival_skill']} | {q['ppo_axis']} / {q['ppo_active']} | {q['vision_axis']} / {q['vision_active']} |\n"
    txt+="\n## 介入后 0.6 秒\n\n| 时机 | 仍有效 | 对手改方向 | 救回局中的改方向 / 仍有效 | 牺牲局中的改方向 / 仍有效 |\n| --- | ---: | ---: | ---: | ---: |\n"
    for route,title in zip(("2","3"),NAMES):
        a,b,c=(z[route][name]["4"] for name in ("all","gain","loss"))
        txt+=f"| {title} | {a['active']} | {a['rival_axis']} | {b['rival_axis']} / {b['active']} | {c['rival_axis']} / {c['active']} |\n"
    txt+=f"""
首次 PPO 和视觉未介入的 {s['pass']['n']} 局中，主记录出现字节差异的有 {s['pass']['physical_bits']} 局。两次 PPO 与两次视觉的末子步压力近似不同分别为 {s['ppo']['pressure']}、{s['vision']['pressure']} 局。即使运动轨迹一致，压力也可能因接触力的汇总次序有细小变化。相机换线模型不读取该项。

本页是探索性复盘。两条路径发生碰撞、路线受阻或先后结束，都可能改变对手后续指令。条件中只保留尚未结束的局，不能由这些比例断言成功诱骗。按早晚分组也不等于随机试验两种时机。数值 0 / 0 表示没有可比较的样本。
"""
    return txt.encode("utf8")


def build(root,dry):
    protocol=lock()
    if dry:
        d,m=gather(True,protocol)
        r=summarize(d)
        immutable(root/"pairs.csv",csv_bytes(d))
        r.update(protocol=protocol,fixture=True,manifests=m,csv=digest(root/"pairs.csv"))
        save(root/"report.json",r)
        immutable(root/"report.md","仅 G16 验收临时记录。".encode("utf8"))
        check(root,True)
    else:
        proof=read(root/"verified.json")
        checked(proof["protocol"]==protocol,"Changed registry")
        for f,h in proof["files"].items():
            checked(digest(root/f)==h,f)
        checked(check(root,False)==proof["proof"],"Inconsistent result")
        r=read(root/"report.json")
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs=list(csv.DictReader(f))
    rows,pages=analyze(pairs,root,dry,protocol)
    reacts=timing(rows)
    checked(reacts["0"]["all"]["0"]["active"]==r["primary"]["all"]["requests"],"Invalid live mask")
    blob=dict(test=dry,rows=rows,pages=pages,chunk=CHUNK,ticks=TICKS,delay=DELAYS,rivals=RIVALS_,
        primary=r["primary"]["all"],repeat=r["repeat"]["all"],stability=r["stability"])
    template=(OUT/"review_template.html").read_text("utf8")
    checked(template.count("__ARCHIVE__")==1,"Template")
    body={"review.html":template.replace("__ARCHIVE__",compact(blob)).encode("utf8"),
          "reactions.json":json.dumps(reacts,indent=2,allow_nan=False).encode(),
          "reactions.md":diagnosis(dry,r,reacts),"recount.py":(ROOT/"g17_recount.py").read_bytes()}
    for file in ("report.json","report.md","pairs.csv"):
        body[file]=(root/file).read_bytes()
    for file in ("plan.json","preflight.json")+(() if dry else ("engine.json","geometry.json","verified.json")):
        body[file]=(OUT/file).read_bytes()
    write_zip(root/"g17_offline.zip",body,"recount.py")
    for file in ("review.html","reactions.json","reactions.md"):
        immutable(root/file,body[file])
    print("G17 review",r["primary"]["all"]["wins"],r["primary"]["all"]["estimate"],r["criteria"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    if not args.self_test and not (OUT/"verified.json").exists():
        raise SystemExit("Awaiting verified G17")
    with TemporaryDirectory() as tmp:
        root=Path(tmp) if args.self_test else OUT
        build(root,args.self_test)
        if args.browser:
            exe=os.environ.get("G17_BROWSER_PYTHON") or shutil.which("python") or sys.executable
            subprocess.run([exe,"-B",str(ROOT/"g17_webtest.py"),str(root)],check=True)


if __name__=="__main__":
    main()
