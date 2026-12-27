"""Read-only merge of two locked G13 cohorts. No simulator or CUDA imports."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import hashlib
import json
import subprocess
import shutil
import argparse
import numpy as np
from strategy_v2.g13_plan import (OUT,N,SEEDS,BASES,RIVALS_,FT,RECORD,END,EXTRA,
    G12,PRIOR,digest,read,checked,folder,design)
from strategy_v2.g13_audit import audit,summary_row,verify_batch
from strategy_v2.g13_report import compute,csv_data
from strategy_v2.g12_audit import transforms
from strategy_v2.g12_report import Score
from strategy_v2.g12_detail import metric
from strategy_v2.g9_data import commands

BRIEF=OUT/"brief"
TICKS=(28,29,30,32,34,36,38,40,42,44,46,48,52,54,60,66,80,100)
KEYS=("q0","colors","values","params","delay","side","opponent","board","orientation","domain")
LABELS={"ppo":"原 PPO","vision":"G11 视觉"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def mm(q):
    return np.rint(1000.*np.concatenate([q[:4],q[4:].reshape(32,3)[:,:2].reshape(-1)])).astype(int).tolist()


def encode(q):
    return json.dumps(q,separators=(",",":"),ensure_ascii=False,allow_nan=False,
                      default=lambda o:o.item() if np.isscalar(o) else o.tolist())


def sample(z,j):
    # Frames are pre-action states. At or after first goal the renderer switches to settled_q.
    if j<=END:
        i=j-RECORD
        return tuple(z[k][:,:,i] for k in ("active","qpos","cmd","skills"))
    i=EXTRA.index(j)
    return tuple(z[k][:,:,i] for k in ("later_live","later_q","later_cmd","later_skill"))


def alert_distances(z):
    """Display only the camera tracks seen before choosing the action. Recheck with field coordinates."""
    tr=z["tracks"][0,:,FT]
    side=z["side"]
    fresh=(tr[:,:,4]>=0)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.6)
    dy=np.maximum(np.abs(tr[:,:,1]-1000.)-266.5,0.)
    gaps=[]
    for player,target in enumerate((200.,2800.)):
        dx=np.maximum(np.abs(tr[:,:,0]-target)-166.5,0.)
        valid=fresh&(tr[:,:,2]==player)
        gaps.append(np.where(valid,np.hypot(dx,dy),np.inf).min(axis=1))
    gap=np.column_stack(gaps)
    i=np.arange(len(gap))
    ordered=np.column_stack([gap[i,side],gap[i,1-side]])
    use=z["signals"][0,:,-1]
    checked(np.isfinite(ordered[use]).all() and np.all(ordered[use,0]-ordered[use,1]>99.999),
            "Camera distances inconsistent with the fork")
    return ordered


def pack_traces(z,offset):
    triggers=z["signals"][0,:,-1]
    idx=np.flatnonzero(triggers)
    samples=[sample(z,t) for t in TICKS]
    data={}
    gaps=alert_distances(z)
    for i in idx:
        arms=[]
        for a in range(3):
            frames=[]
            for live,q,v,k in samples:
                if not live[a,i]:
                    frames.append(None)
                    continue
                pose=mm(q[a,i])
                cmd=np.rint(v[a,i].reshape(-1)*1000.).astype(int).tolist()
                frames.append([pose,cmd,k[a,i].tolist()])
            frames.append([mm(z["settled_q"][a,i]),None,None])
            arms.append(frames)
        data[str(offset+i)]=[z["colors"][i].tolist(),arms,[round(float(m),2) for m in gaps[i]]]
    # Collect changes at fixed timestamps. Responses are conditional on both paths still running.
    s=z["side"]
    tr=[]
    for (live,q,v,k),t in zip(samples,TICKS):
        ref=[]
        directions=commands(v,s)
        for j in (1,2):
            valid=triggers&live[0]&live[j]
            delta=metric(q[j],z["colors"],1-s)-metric(q[0],z["colors"],1-s)
            ref.append(np.column_stack([valid,directions[0,:,0]!=directions[j,:,0],
                   directions[0,:,1]!=directions[j,:,1],k[0,:,1]!=k[j,:,1],k[j,:,0]==11,delta]))
        tr.append(np.stack(ref,1))
    return data,np.stack(tr,1)


def dry_batch(base,j,tag):
    from strategy_v2.g13_preflight import fixture,prefix
    with np.load(G12/(tag+".npz"),allow_pickle=False) as f:
        source=dict(f)
    z=fixture(source,base,prefix(base,j,source))
    keep=verify_batch(z,base,tag,fixture_seed=PRIOR)
    # Exercise the replay UI on a handful of identical paths. No action label is persisted.
    z["signals"]=z["signals"].copy()
    ids=np.flatnonzero(z["signals"][0,:,3])[:5]
    z["signals"][:,ids,4:]=True
    return z,keep


def gather(base,dry=False):
    inputs={}
    if not dry:
        root=folder(base)
        meta=read(root/"verified.json")
        checked(meta["protocol"]==design(),"Incompatible protocol")
        for name,h in meta["archive"].items():
            checked(digest(root/name)==h,name)
        inputs[base]=digest(root/"verified.json")
    rows=[]
    traces={}
    frames=[]
    snapshots={}
    for j,tag in enumerate(SEEDS):
        z,keep=dry_batch(base,j,tag) if dry else audit(base,tag)
        snapshots[tag]={k:z[k] for k in KEYS}
        rec=summary_row(z,keep)
        rows.append(rec)
        cases,state=pack_traces(z,N*j)
        traces.update(cases)
        frames.append(state)
    transforms(snapshots)
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    d["keep"]=~np.isin(d["board"],d["board"][~d["keep"]])
    rep=compute(d,base)
    if not dry:
        prior=read(root/"report.json")
        checked(all(prior[k]==v for k,v in rep.items()),"Official G13 result mismatch")
        checked(csv_data(d)==(root/"pairs.csv").read_bytes(),"Inconsistent CSV")
    else:
        prior=rep
    return dict(d=d,ref=prior,traces=traces,states=np.concatenate(frames),snapshots=snapshots,inputs=inputs)


def diagnostic(pack):
    d=pack["d"]
    state=pack["states"]
    on=d["signals"][:,-1]
    u=d["win"][:,0]
    v=d["win"][:,2]
    repeat=d["win"][:,1]
    scope=d["keep"]&on
    result={}
    for name,group in [("requested",scope),("rescued",scope&(v>u)),("sacrificed",scope&(v<u)),
                        ("stable_rescue",scope&(u==0)&(repeat==0)&(v==1)),
                        ("stable_sacrifice",scope&(u==1)&(repeat==1)&(v==0))]:
        rec=result[name]=dict(n=int(group.sum()),layouts=len(set(d["board"][group])),steps={})
        for j,t in enumerate(TICKS):
            step=rec["steps"][str(t)]={}
            for arm,key in enumerate(("repeat","intervention")):
                q=state[group,j,arm]
                valid=q[q[:,0]>.5]
                step[key]=dict(n=len(valid),own_axis=int(valid[:,1].sum()),rival_axis=int(valid[:,2].sum()),
                         rival_skill=int(valid[:,3].sum()),skill11=int(valid[:,4].sum()),
                         rival_gap_mm=None if not len(valid) else round(float(np.median(valid[:,5])),2))
    return result


def paired(packs):
    a,b=(packs[k] for k in BASES)
    for tag in SEEDS:
        for k in KEYS:
            checked(np.array_equal(a["snapshots"][tag][k],b["snapshots"][tag][k]),"Cross-cohort mismatch "+k)
    x=a["d"]
    y=b["d"]
    keep=x["keep"]&y["keep"]
    checked(keep.any(),"No overlapping complete seeds")
    score=Score(dict(x,keep=keep))
    p=x["signals"][:,-1]
    q=y["signals"][:,-1]
    raw=x["win"][:,0]
    visual=y["win"][:,0]
    pa=np.where(p,x["win"][:,2],raw)
    qa=np.where(q,y["win"][:,2],visual)
    studies={}
    for name,delta in (("visual_minus_ppo",visual-raw),("both_enabled_visual_minus_ppo",qa-pa),
                    ("intervention_interaction",(qa-visual)-(pa-raw))):
        studies[name]={k:score.interval(delta,k0&keep) for k,k0 in score.groups.items()}
    scopes=dict(all=keep,vision_prefix_used=keep&y["prefix_changed"],no_prefix_change=keep&~y["prefix_changed"])
    overlap={k:dict(n=int(v.sum()),both=int((p&q&v).sum()),ppo_only=int((p&~q&v).sum()),
                    vision_only=int((q&~p&v).sum()),neither=int((~p&~q&v).sum())) for k,v in scopes.items()}
    return dict(contrasts=studies,overlap=overlap,layouts=len(set(x["board"][keep])))


def browser_payload(pack):
    d=pack["d"]
    data=[]
    for i in range(len(d["keep"])):
        arms=[]
        for j in range(3):
            t=d["time"][i,j]
            event=(2 if t>0 else 3) if d["pending"][i,j] else 0 if d["win"][i,j] else 1
            arms.append([event,round(float(t),5),int(d["risk"][i,j])])
        data.append([int(d[k][i]) for k in ("board","domain","orientation","side","opponent","keep",
               "prefix_changed","active")]+[d["signals"][i].astype(int).tolist(),int(d["movement"][i]),
               arms,d["proposal"][i].astype(int).tolist()])
    return dict(rows=data,trace=pack["traces"])


def table_text(agg):
    test=agg["test"]
    main=agg["cohorts"]["ppo"]
    primary=main["comparisons"]["vs_first"]["all"]
    z=primary["estimate"]
    status="达到人工复核门槛，未自动部署" if main["eligible_for_review"] else "未达到晋级条件，继续使用原 PPO"
    headline=f"主比较 {primary['wins'][0]} → {primary['wins'][1]} 胜，配对差 {z['pp']:+.3f} 个百分点，95% 区间 {z['ci']}。{status}。"
    if test:
        headline="仅测试排版。无 G13 结论。"
    txt=f"""# 金球 G13 两组复盘

**{headline}**

[交互复盘](replay.html) · [冻结方案](plan.json) · [主组逐局表](ppo/pairs.csv) · [视觉次组逐局表](vision/pairs.csv) · [合并统计](summary.json)

两组各从本组 4.20 秒快照分叉，比较相同基线、重放和一次合法技能 11。原 PPO 是唯一主组，G11 视觉是独立的次要比较。视觉基线可以在前 3.00 / 3.60 秒选一次路线，沿用原 G11 的无车边间隙限制版本。下列差值均以本组全部有效起点为分母。

| 基线 | 起点 | 距离告警 | 再过几何 | 技能可用 | 本次切换 | 涉及棋阵 | 救回 / 牺牲 | 风险局 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for base in BASES:
        r=agg["cohorts"][base]
        f=r["funnel"]["all"]
        risk=r["comparisons"]["vs_first"]["all"]["risk"]
        txt+=f"| {LABELS[base]} | {f['n']} | {f['warn']} | {f['both']} | {f['both_and_feasible']} | {f['request']} | {f['boards_intervened']} | {f['rescued']} / {f['sacrificed']} | {risk[0]} → {risk[1]} |\n"
    txt+="\n技能可用要求项目规划器和策略动作掩码同时通过，已在执行或原策略已拟选 11 时跳过。未请求的局沿用本组首次基线。只要己方任一风险标记出现便计 1 局。救回和牺牲为相对本组首次基线的纯胜变化，重放自身也可能不同。\n"
    for base in BASES:
        r=agg["cohorts"][base]
        z=r["comparisons"]["vs_first"]
        f=r["funnel"]["all"]
        comparison=r["comparisons"]["vs_repeat_requested"]["all"]["estimate"]
        drift=r["comparisons"]["raw_repeat"]["all"]
        diag=agg["behavior"][base]
        txt+=f"""
## {LABELS[base]}分层

实际介入时，首次基线、原样重放、解围各赢 {f['wins_on_requests'][0]}、{f['wins_on_requests'][1]}、{f['wins_on_requests'][2]} 局。只在请求处换用重放作参照，全部起点胜率差为 {comparison['pp']:+.3f} 个百分点，区间 {comparison['ci']}。重放全部起点本身有 {drift['gain']} 局转胜、{drift['loss']} 局转非胜。两次参考均输或未分胜负而解围胜出共 {diag['stable_rescue']['n']} 次，两次参考均胜而解围未赢共 {diag['stable_sacrifice']['n']} 次。

获胜一支在前 8 秒完成首球的变化中，解围救回 {z['all']['early_gain']} 局、牺牲 {z['all']['early_loss']} 局。获胜一支在 8 秒后完成首球的变化中，救回 {z['all']['late_gain']} 局、牺牲 {z['all']['late_loss']} 局。这个划分只统计纯胜翻转，不包括双方都赢但结束早晚不同的情况。

| 分组 | 介入 / 起点 | 基线胜 → 策略胜 | 风险 | 胜率差及 95% 区间，百分点 |
| --- | ---: | ---: | ---: | --- |
"""
        for key,label in (("all","合计"),("red","红"),("white","白"),("main","标准"),("random","随机"),
                          ("main_red","标准红"),("main_white","标准白"),("random_red","随机红"),("random_white","随机白"),
                          ("A_red","A 红"),("B_white","B 白"),("B_red","B 红"),("A_white","A 白"),
                          ("random_delay","随机有延迟"),("random_immediate","随机无延迟"),
                          *((("op_"+o),o) for o in RIVALS_)):
            if key not in z:
                continue
            row=z[key]
            a=row["estimate"]
            txt+=f"| {label} | {r['funnel'][key]['request']} / {row['n']} | {row['wins'][0]} → {row['wins'][1]} | {row['risk'][0]} → {row['risk'][1]} | {a['pp']:+.3f} {a['ci']} |\n"
        txt+="\n对手主速度方向与本组基线不同的起点数如下。每个时点只计两条轨迹都还在对局的已请求起点。对手技能变化指解围支与基线执行的技能编号不同。\n\n| 秒 | 解围支 / 仍有效 | 原样重放 / 仍有效 | 对手技能变化 | 解围支仍执行技能 11 |\n| --- | ---: | ---: | ---: | ---: |\n"
        for t in (28,32,36,40,48,54,60,80,100):
            item=diag["requested"]["steps"][str(t)]
            l,h=item["intervention"],item["repeat"]
            txt+=f"| {t*.15:.2f} | {l['rival_axis']} / {l['n']} | {h['rival_axis']} / {h['n']} | {l['rival_skill']} | {l['skill11']} |\n"
        txt+="\n主速度方向按场地轴划分，低于 0.10 m/s 计为停。零分母表示无剩余对局。碰撞、避障和浮点重放都可能引发分歧，方向变化不能证明对方有意改变战术。\n"
    q=agg["cross"]
    o=q["overlap"]["all"]
    c=q["contrasts"]
    txt+=f"""
## 两组共同起点

两组核对了相同棋阵、初始位置、颜色、棋值、执方、对手、物理参数和延迟。共有 {o['n']} 个完整起点。两组都切 {o['both']}，只在原 PPO 组切 {o['ppo_only']}，只在视觉组切 {o['vision_only']}，都不切 {o['neither']}。两组各自重新仿真，对局到了 4.20 秒时可能已是不同局面。跨组比较只描述整套策略在相同开局上的表现。

| 跨组比较 | 差值与区间，百分点 |
| --- | --- |
"""
    for name,label in (("visual_minus_ppo","未加解围时，视觉减原 PPO"),("both_enabled_visual_minus_ppo","均加解围后，视觉减原 PPO"),
                       ("intervention_interaction","解围相对各自基线的增量，视觉组减原 PPO 组")):
        result=c[name]["all"]
        txt+=f"| {label} | {result['pp']:+.3f} {result['ci']} |\n"
    txt+="""
180° 中心对称时同时交换执方与棋色，A 红对应 B 白，B 红对应 A 白。同一个基准棋阵的所有角色、物理条件和对手放入同一簇。置信区间采用 16384 次整簇重抽。分层、时间和跨组结果均为诊断，未校正多次比较。阈值、候选和主比较在采集前固定。

离线使用时直接打开 replay.html。执行 `python -I recount.py` 可用标准库校验压缩包并重数全部结果。完整复算需原项目和已验证的两组原始数组，在项目根运行 `python -B -m strategy_v2.g13_merge`。
"""
    return txt


def merge(packs,root,dry=False):
    inputs={k:v for p in packs.values() for k,v in p["inputs"].items()}
    agg=dict(test=dry,inputs=inputs,cross=paired(packs),behavior={k:diagnostic(p) for k,p in packs.items()},
             cohorts={k:v["ref"] for k,v in packs.items()})
    payload=dict(test=dry,groups={k:browser_payload(p) for k,p in packs.items()},ticks=list(TICKS),rivals=list(RIVALS_),
               headline={k:pack["ref"]["comparisons"]["vs_first"]["all"] for k,pack in packs.items()})
    head=(BRIEF/"template.html").read_text("utf8")
    review=head.replace("__ARCHIVE__",encode(payload))
    body={"replay.html":review.encode("utf8"),"summary.json":json.dumps(agg,indent=2,allow_nan=False).encode(),
          "combined.md":table_text(agg).encode("utf8"),"recount.py":(BRIEF/"recount.py").read_bytes(),
          "plan.json":(OUT/"plan.json").read_bytes(),"preflight.json":(OUT/"preflight.json").read_bytes()}
    for base,pack in packs.items():
        body[base+"/pairs.csv"]=csv_data(pack["d"])
        if not dry:
            for name in ("README.md","report.json","verified.json","geometry.json"):
                body[base+"/"+name]=(folder(base)/name).read_bytes()
    body["SHA256.json"]=json.dumps({k:sha(v) for k,v in sorted(body.items())},indent=2).encode()
    path=root/"g13_offline.zip"
    with ZipFile(path,"w") as z:
        for k,v in sorted(body.items()):
            z.writestr(ZipInfo(k),v,compress_type=ZIP_DEFLATED)
    with ZipFile(path) as z,TemporaryDirectory() as tmp:
        z.extractall(tmp)
        subprocess.run([sys.executable,"-B","-I","recount.py"],cwd=tmp,check=True)
    for file in ("summary.json","replay.html","combined.md"):
        (root/file).write_bytes(body[file])
    print("Checked",path,path.stat().st_size,sha(path.read_bytes()))
    return agg


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true",help="Use disposable G12 fixtures, write no G13 outcomes.")
    parser.add_argument("--browser",action="store_true",help="Also verify offline UI with Playwright on the system Python.")
    args=parser.parse_args()
    if not args.self_test:
        for base in BASES:
            if not (folder(base)/"verified.json").exists():
                raise SystemExit("Waiting for verified G13 group: "+base)
    with TemporaryDirectory() as tmp:
        root=Path(tmp) if args.self_test else OUT
        packs={k:gather(k,args.self_test) for k in BASES}
        report=merge(packs,root,args.self_test)
        if args.browser:
            exe=os.environ.get("G13_BROWSER_PYTHON") or shutil.which("python") or sys.executable
            subprocess.run([exe,"-B",str(BRIEF/"webtest.py"),str(root)],check=True)
        if args.self_test:
            checked(report["cross"]["overlap"]["all"]["n"]==1920,"Fixture coverage")
            print("Temporary G12 fixtures verified; no G13 results written.")
        else:
            for k,r in report["cohorts"].items():
                print(k,r["comparisons"]["vs_first"]["all"],r["funnel"]["all"])
            print("paired",report["cross"]["overlap"]["all"])


if __name__=="__main__":
    main()
