"""Independent CPU replay generator. Requires both verified archive and raw arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
from base64 import b64encode
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from strategy_v2.g16_stability import (ROOT,OUT,OLD,RIVALS,TAGS,MODES,sha,read,check,audit,historical,csv_drift)
from strategy_v2.g15_review import TICKS,trace
from strategy_v2.g15_package import write_zip
from strategy_v2.g16_eval import LABELS
from strategy_v2.g12_report import immutable

CHUNK=48


def encode(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def payload(d,pairs,report,stats,dry):
    archive=OLD if dry else OUT
    pages=[]
    rows=[]
    for rank,tag in enumerate(TAGS):
        with np.load(archive/(tag+".npz"),allow_pickle=False) as z:
            raw={k:z[k] for k in ("colors","active","qpos","skills","cmd","later_live",
                                "later_q","later_skill","later_cmd","settled_q","winner")}
        for start in range(0,480,CHUNK):
            block=[]
            for i in range(start,start+CHUNK):
                j=480*rank+i
                if not d["include"][j]:
                    block.append(None)
                    continue
                block.append(trace(raw,i))
                rawresult=[]
                for k in range(4):
                    t=float(d["time"][j,k])
                    w=raw["winner"][k,i]
                    outcome=0 if w==int(d["side"][j]) else 1 if w>=0 else 2 if t else 3
                    rawresult.append([outcome,round(t,6),int(d["risk"][j,k])])
                code={n:int(d[n][j]) for n in MODES}
                code.update(ppo=0,repeat=1)
                r=pairs[j]
                row=dict(id=j,board=int(r["board"]),side=r["side"],domain=r["domain"],opponent=r["opponent"],
                      mirror=r["mirror"],active=int(r["legal"]),route=code,results=rawresult,
                      pred=[round(float(r[k]),5) for k in ("pred_lower","pred_risk")])
                for k in ("physical_bits","recorded_bits","pressure","cmd_first","qpos_first","flip","flag",
                          "qpos","cmd","gold_time","settled_q","winner","skills","score"):
                    row[k]=int(d[k][j])
                for k in ("car_mm","disc_mm"):
                    row[k]=float(d[k][j])
                rows.append(row)
            pages.append(b64encode(gzip.compress(encode(block).encode(),compresslevel=4,mtime=0)).decode("ascii"))
    return dict(rows=rows,chunk=CHUNK,pages=pages,ticks=TICKS,labels=LABELS,rivals=RIVALS,fixture=dry,
        headline=report["comparisons"]["robust"]["all"],hist=stats["historical"]["all"],
        mask=report["engine"]["settings"].get("mask") if not dry else None)


def explain(s,r):
    old=s["historical"]["all"]
    a=s["replay"]["all"]
    if s["fixture"]:
        summary="旧 G15 的临时验收，不属于 G16 新棋阵。"
    elif not a["recorded_bits"]:
        summary="两条 PPO 在所检查的离散记录上逐位一致。"
    elif not a["physical_bits"]:
        summary="两条 PPO 的采样位姿、活动状态、命令、技能与终局位姿逐位一致。其他记录仍有差别。"
    else:
        summary="两条 PPO 仍有状态或命令记录不一致。"
    x=f"""# G16 · 盲测与重放稳定性复核

**{summary}** 本轮纳入 {a['n']} 个配对起点，首跑和重放之间有 {a['flip']} 局纯胜翻转、{a['winner']} 局胜方编码差别、{a['gold_time']} 局首球时间差别。

[逐帧复盘](review.html) · [主报告](report.md) · [机器可读复核](stability.json) · [逐局差异](drift.csv) · [逐局分支](pairs.csv)

对每个起点，原 PPO 和原样重放从同一 3.60 秒快照出发。位置、技能和指令在 1.80 至 6.90 秒每 150 ms 采样，7.20 至 15.00 秒每 300 ms 采样，另记各支终局。对手所见与触板近似等辅助记录仅覆盖第一段。实数比较先按原始浮点值逐元素判断，另对字节逐位比对。首拍计时均从金球开始。未记录的中间物理子步不在核验范围。

| 出现差异的起点 | 历史 G15，{old['n']} 局 | 当前样本，{a['n']} 局 |
| --- | ---: | ---: |
"""
    for k,title in (("flip","己方单独获胜与否"),("winner","胜方编码"),("score","任一方得分"),("gold_time","首球时间"),
                ("flag","己方风险是否出现"),("foul_counts","双方任一风险计数"),("active","活动状态"),
                ("cmd","速度命令"),("skills","技能编号"),("qpos","采样位姿"),("settled_q","终局位姿"),
                ("physical_bits","位姿、活动、技能或命令的字节差异"),("recorded_bits","上项及所核对辅助记录的字节差异"),
                ("local","本车局部状态"),("tracks","相机跟踪"),("pressure","触板受力近似"),("contact","几何接触标记"),
                ("car_mm_above_1mm","同时在场的车身位置相差超过 1 mm"),("disc_mm_above_1mm","同时在场的棋子位置相差超过 1 mm")):
        x+=f"| {title} | {old[k]} | {a[k]} |\n"
    x+=f"""
在两支同时仍在场的采样时点，车身中心最大差值 {a['car_mm_max']:.6g} mm，棋子中心最大差值 {a['disc_mm_max']:.6g} mm。比较按相同车和棋子编号进行，旋转角未混入距离。压力近似最大绝对差 {a['max_pressure_abs']:.6g}，来自仿真末子步，并非实测传感器。旧 G15 与当前实验使用不同棋阵，横向数字不能作为同一批棋阵上引擎修复的因果效应。

## 分支独立复算

复核直接读取四条物理分支，按终局棋子中心与得分区边界重新计分，并核对控制选择和逐局表。先对每个起点分别计算候选相对首跑和重放的差，再按整棋阵重新抽样。九项策略的保守胜差、两个参照、平均参照、最坏风险差共 45 个区间均与主报告核对。所有策略共用起点与分支，统计时不当成独立对局。

| 策略 | 选定路线的胜局 | 风险局 | 介入处两参照纯胜翻转 | 保守净增胜 | 最坏风险差 |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for mode,label in LABELS.items():
        q=s["verified"][mode]
        x+=f"| {label} | {q['wins']} | {q['flags']} | {q['request_replay_flips']} | {q['lower']:+d} | {q['upper_flags']:+d} |\n"
    x+="\n## 补充比较\n\n以下为验收阶段的描述性对比，使用同一条首次 PPO 填充未改线局。正净胜表示主候选多赢，正风险差表示主候选风险更多。每个区间按 48 个完整基准棋阵中的有效部分整簇抽样，未校正多重检验。\n\n| 主候选减去 | 路线不同 | 净胜 | 风险差 | 胜率差 95% 区间，百分点 |\n| --- | ---: | ---: | ---: | --- |\n"
    for name,q in s["robust_minus"].items():
        x+=f"| {LABELS[name]} | {q['changed']} | {q['net']:+d} | {q['flags']:+d} | {q['ci']} |\n"
    x+="\n此处仅检验 PPO 的重复运行，未重放早改或晚改动作本身。所有采样一致也不能说明不同操作系统、驱动、显卡或实体车的行为相同。解压离线包后运行 python -B -I recount.py 可独立重数逐局表和文件哈希。完整物理验收仍需原始数组和锁定的运行环境。\n"
    return x.encode("utf8")


def build(root,dry):
    if dry:
        from strategy_v2.g16_eval import run
        from strategy_v2.g16_run import lock
        run(root,True,lock())
    s,d,rows,r=audit(root,dry)
    s["historical"]=historical()
    data=payload(d,rows,r,s,dry)
    template=(OUT/"replay_template.html").read_text("utf8")
    check(template.count("__ARCHIVE__")==1,"Template")
    body={"review.html":template.replace("__ARCHIVE__",encode(data)).encode("utf8"),
          "stability.json":json.dumps(s,indent=2,allow_nan=False).encode(),"drift.csv":csv_drift(d),
          "stability.md":explain(s,r),"recount.py":(ROOT/"g16_recount.py").read_bytes()}
    for f in ("report.md","report.json","pairs.csv"):
        body[f]=(root/f).read_bytes()
    for f in ("plan.json","training.json","fit.json","preflight.json")+(() if dry else ("verified.json","engine.json","geometry.json")):
        body[f]=(OUT/f).read_bytes()
    write_zip(root/"g16_offline.zip",body,"recount.py")
    for k in ("review.html","stability.json","stability.md","drift.csv"):
        immutable(root/k,body[k])
    print("Stability",s["replay"]["all"],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    if not args.self_test and not (OUT/"verified.json").exists():
        raise SystemExit("Awaiting G16 verified.json")
    with TemporaryDirectory() as tmp:
        root=Path(tmp) if args.self_test else OUT
        build(root,args.self_test)
        if args.browser:
            exe=os.environ.get("G16_BROWSER_PYTHON") or shutil.which("python") or sys.executable
            subprocess.run([exe,"-B",str(ROOT/"g16_webtest.py"),str(root)],check=True)


if __name__=="__main__":
    main()
