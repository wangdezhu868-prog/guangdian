"""G16 independent CPU evaluation, G15-format archive. No renderer, CUDA or fitting imports."""
import argparse
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from strategy_v2.g16_run import (OUT,ROOT,SEED,TAGS,ARMS,RIVALS_,N,LAYOUTS,lock,patch_meta,save,read,digest,checked)
from strategy_v2.g16_live import Driver,observables,choose,predict,read_model
from strategy_v2.g15_audit import assemble,validate,choices as previous,transforms,load_raw,FT
from strategy_v2.g12_report import Score,immutable,BOOT_N,BOOT

LABELS=dict(robust="轨迹双参照",mean="平均参照",no_risk_gate="取消风险筛选",no_path="去显式轨迹",vision="G11 视觉",
            keep="G15 推迟",extra="G15 扩展",late="仅 G11 晚改",race="全部合法且未持棋早改")


def batch(tag,dry,protocol):
    if dry:
        return load_raw(tag,False,digest(OUT.parent/"g15/plan.json"))
    engine=read(OUT/"engine.json")
    checked(engine["protocol"]==protocol and patch_meta(engine["patch"]["entry"])==engine["patch"],"Changed engine")
    m=read(OUT/(tag+".json"))
    p=OUT/(tag+".npz")
    checked(m["engine"]==digest(OUT/"engine.json") and m["tag"]==tag and m["seed"]==SEED and
            m["protocol"]==protocol and m["digest"]==digest(p),"Invalid archive")
    geometry=read(OUT/"geometry.json")
    checked(geometry["shape"]=="box294" and geometry["full_width_mm"]==[294,294],"Wrong geometry")
    for n,h in geometry["sources"].items():
        checked(digest(ROOT.parent/n)==h,n)
    with np.load(p,allow_pickle=False) as f:
        z=dict(f)
    return z,validate(z,tag,SEED),m


def select(d,driver):
    old,info=previous(d)
    x,base,legal,_,fast=observables(driver.cam,d["hist"][:,0],d["tr"][:,0],d["st"][:,0],d["side"],d["active"][:,0])
    y=predict(x,driver.model)
    b=predict(base,read_model(OUT/"base.npz"))
    a={mode:choose(y,legal,mode) for mode in ("robust","mean","no_risk_gate")}
    a.update(no_path=choose(b,legal),vision=old["vision"],keep=old["keep"],extra=old["extra"],
             late=np.where(info["late"],3,0),race=np.where(legal,2,0))
    return a,dict(pred=y,base_pred=b,legal=legal,fast=fast)


def load(protocol,dry):
    driver=Driver()
    rows=[]
    logs={}
    states={}
    for tag in TAGS:
        z,k,m=batch(tag,dry,protocol)
        d=assemble(z,k,tag.startswith("random"))
        d.update(orientation=z["orientation"],delay=z["delay"],time=z["gold_time"].T,
                 motion=np.linalg.norm(z["cmd"][2,:,FT,0]-z["cmd"][0,:,FT,0],axis=1)>.05,
                 drift_xyz=np.max(np.abs(z["settled_q"][0]-z["settled_q"][1]),axis=1),
                 drift_cmd=(z["cmd"][0]!=z["cmd"][1]).any((1,2,3)) |
                           (z["later_cmd"][0]!=z["later_cmd"][1]).any((1,2,3)),
                 drift_path=(z["qpos"][0]!=z["qpos"][1]).any((1,2)) |
                            (z["later_q"][0]!=z["later_q"][1]).any((1,2)),
                 drift_time=z["gold_time"][0]!=z["gold_time"][1])
        a,aux=select(d,driver)
        for name,v in a.items():
            for arm,t in ((2,FT),(3,FT+4)):
                checked((z["override"][arm,v==arm,t]==1).all(),"Unexecuted route "+name)
        tested=set()
        for side in (0,1):
            for mode in ("robust","mean","race"):
                tested.update(np.flatnonzero((z["side"]==side)&(a[mode]==2))[:4].tolist())
        for i in sorted(tested):
            driver.reset()
            s=slice(FT-5,FT+1)
            q=driver.advise(20,z["local"][0,i,s],z["tracks"][0,i,s],z["cmd"][0,i,FT-5:FT,0],
                            int(z["side"][i]),z["state"][0,i,0])
            checked((q["skill"] is not None)==(a["robust"][i]==2),"Single-car forecast")
            if q["skill"] is not None:
                checked(q["skill"]==z["skills"][2,i,FT,0],"Wrong skill")
        states[tag]={key:z[key] for key in ("q0","colors","values","params","delay")}
        logs[tag]=dict(meta=m,driver_cases=len(tested))
        rows.append({**d,**aux,**{"a_"+n:v for n,v in a.items()}})
    transforms(states)
    d={k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
    b=d["board"]
    checked(len(set(b))==LAYOUTS and np.all(np.bincount(b-b.min())==40),"Layout count")
    d["keep"]=~np.isin(b,b[~d["keep"]])
    checked(d["keep"].any(),"No complete base layout")
    return d,logs


def delta(d,a):
    i=np.arange(len(a))
    used=(a!=0)[:,None]
    win=(d["win"][i,a,None]-d["win"][:,:2])*used
    risk=(d["risk"][i,a,None]-d["risk"][:,:2])*used
    return win,risk


def compute(d):
    s=Score(d)
    s.groups["strong"]=np.isin(d["opponent"],[3,4])
    k=d["keep"]
    rec={}
    for name in LABELS:
        a=d["a_"+name]
        q,r=delta(d,a)
        table={}
        for group,mask in s.groups.items():
            f=k&mask
            if not f.any():
                continue
            used=(a!=0)&f
            stats=dict(n=int(f.sum()),requests=int(used.sum()),early=int(((a==2)&f).sum()),
                 speed_changed=int((f&(a==2)&d["motion"]).sum()),
                 net=q[f].sum(0).astype(int).tolist(),risk=r[f].sum(0).astype(int).tolist(),
                 lower=s.interval(q.min(1),f),upper_risk=int(r[f].max(1).sum()),
                 gain_both=int((f&(q.min(1)>0)).sum()),loss_either=int((f&(q.min(1)<0)).sum()))
            if group=="all":
                stats.update(first=s.interval(q[:,0],f),repeat=s.interval(q[:,1],f),
                             mean=s.interval(q.mean(1),f),worst_flags=s.interval(r.max(1),f))
            table[group]=stats
        rec[name]=table
    p=rec["robust"]
    checks=dict(complete=p["all"]["lower"]["layouts"]==48,
         interval=p["all"]["lower"]["ci"][0]>0,
         signs=all(p[k]["lower"]["delta"]>0 for k in ("main","random","red","white","A","B","strong")),
         risk=p["all"]["upper_risk"]<=0)
    repeat=s.compare(np.ones(len(k),int))
    drift=dict(first=repeat["all"],same_win=int((k&(d["win"][:,0]==d["win"][:,1])).sum()),
           flag_changed=int((k&(d["risk"][:,0]!=d["risk"][:,1])).sum()),
           final_changed=int((k&(d["drift_xyz"]>0)).sum()),command_changed=int((k&d["drift_cmd"]).sum()),
           path_changed=int((k&d["drift_path"]).sum()),time_changed=int((k&d["drift_time"]).sum()),
           groups={g:repeat[g] for g in ("main","random","red","white","A","B","strong")})
    return dict(comparisons=rec,replay=drift,checks=checks,eligible_for_review=all(checks.values()))


def csv_bytes(d):
    buf=io.StringIO(newline="")
    for i,b in enumerate(d["board"]):
        row=dict(board=b,included=int(d["keep"][i]),side=int(d["side"][i]),mirror="AB"[d["orientation"][i]],
            domain=("main","random")[d["domain"][i]],opponent=RIVALS_[d["opponent"][i]],
            legal=int(d["legal"][i]),fast=int(d["fast"][i]),pred_lower=d["pred"][i,0],pred_risk=d["pred"][i,2])
        for j,key in enumerate(ARMS):
            row[key+"_win"]=int(d["win"][i,j])
            row[key+"_flag"]=int(d["risk"][i,j])
            row[key+"_seconds"]=float(d["time"][i,j])
        for name in LABELS:
            row[name+"_arm"]=ARMS[d["a_"+name][i]]
        if i==0:
            w=csv.DictWriter(buf,fieldnames=list(row))
            w.writeheader()
        w.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def text_report(r):
    p=r["comparisons"]["robust"]["all"]
    s=r["replay"]
    f=s["first"]
    z=p["lower"]
    verdict="符合进一步人工复核门槛" if r["eligible_for_review"] else "未达到晋级条件"
    txt=f"""# G16 金球 · 双参照早换线

**主候选在 {p['n']} 个起点提前改线 {p['requests']} 次。逐局取两参照中更保守的一次，净增 {int(z['delta']):+d} 胜，差值 {z['pp']:+.3f} 个百分点，95% 区间 {z['ci']}。{verdict}，默认 PPO 未改动。**

原 PPO 首跑与重放分别赢 {f['wins'][0]}、{f['wins'][1]} 局。重放有 {f['gain']} 局转胜，{f['loss']} 局转非胜。风险标记变化 {s['flag_changed']} 局，终局位姿数值不同 {s['final_changed']} 局，进球时间不同 {s['time_changed']} 局。前 15 秒离散采样指令存在差异 {s['command_changed']} 局，采样姿态存在差异 {s['path_changed']} 局。物理配置见 [engine.json](engine.json)。

主候选仅在 3.00 秒决策。未介入沿用各自对照的结果，贡献为零。双参照的保守量是每局候选收益分别减去两条 PPO 结果后取较小值，再求和。风险取每局较大增量。两次重放不覆盖所有物理不确定性，这个保守量不是胜率置信下界。候选只展开过一次，改线分支本身的重复误差未被测量。

| 策略 | 提前 / 总介入 | 对首跑 / 重放增胜 | 逐局保守净胜 | 风险差两参照 | 最坏风险差 |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for key,label in LABELS.items():
        a=r["comparisons"][key]["all"]
        txt+=f"| {label} | {a['early']} / {a['requests']} | {a['net']} | {int(a['lower']['delta']):+d} | {a['risk']} | {a['upper_risk']:+d} |\n"
    txt+="\n## 主候选分层\n\n| 条件 | 介入 / 总数 | 对首跑 / 重放增胜 | 逐局保守差及区间，百分点 | 最坏风险差 |\n| --- | ---: | ---: | --- | ---: |\n"
    for g in ("main","random","red","white","A","B","A_red","B_white","B_red","A_white","strong",*("op_"+v for v in RIVALS_)):
        e=r["comparisons"]["robust"][g]
        txt+=f"| {g} | {e['requests']} / {e['n']} | {e['net']} | {e['lower']['pp']:+.3f} {e['lower']['ci']} | {e['upper_risk']:+d} |\n"
    txt+="\nA 原阵，B 旋转 180° 并交换双方颜色。strong 为 raid 与 buzzer。区间按每个基准棋阵的 40 个起点整簇重抽 16,384 次。次组仅用于诊断，未做多重校正。去显式轨迹组仍保留原视觉模型中已有的运动摘要。风险标记不等于正式比赛罚分。\n"
    return txt.encode("utf8")


def recount(root,dry,rep):
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    checked(len(data)==len(set(tuple(r[k] for k in ("board","side","domain","mirror","opponent")) for r in data))==1920,"Repeated start")
    values={}
    for tag in TAGS:
        path=(OUT.parent/"g15" if dry else OUT)/(tag+".npz")
        checked(digest(path)==rep["batches"][tag]["meta"]["digest"],"Hash")
        group=[r for r in data if r["domain"]+"_"+r["mirror"]==tag]
        with np.load(path,allow_pickle=False) as f:
            winner,side,flags,board=f["winner"],f["side"],f["foul_counts"],f["board"]
        checked(len(group)==N,"Coverage")
        for i,r in enumerate(group):
            checked(int(r["side"])==side[i] and int(r["board"])==board[i],"Alignment")
            for j,k in enumerate(ARMS):
                checked(int(r[k+"_win"])==(winner[j,i]==side[i]) and int(r[k+"_flag"])==flags[j,i,side[i]].any(),"Outcome")
            take=int(r["legal"]) and float(r["pred_lower"])>.02 and float(r["pred_risk"])<=0.
            checked(r["robust_arm"]==("race" if take else "ppo"),"Threshold")
            if r["included"]=="1":
                v=int(r["race_win"])-max(int(r["ppo_win"]),int(r["repeat_win"])) if take else 0
                values.setdefault(int(r["board"]),[]).append(v)
    checked(all(len(v)==40 for v in values.values()),"Incomplete cluster")
    effects=np.array([sum(values[k])/40. for k in sorted(values)])
    idx=np.random.default_rng(BOOT).integers(0,len(effects),size=(BOOT_N,len(effects)))
    q=rep["comparisons"]["robust"]["all"]["lower"]
    checked(np.allclose(np.percentile(effects[idx].mean(1)*100.,[2.5,97.5]),q["ci"],rtol=0.,atol=.000051)
            and abs(effects.mean()*100.-q["pp"])<.000051,"Independent interval")
    return dict(layouts=len(values),starts=len(values)*40,raw=4*len(data))


def run(root,dry,protocol):
    d,logs=load(protocol,dry)
    r=compute(d)
    r.update(protocol=protocol,fixture=dry,batches=logs,engine=None if dry else read(OUT/"engine.json"))
    immutable(root/"pairs.csv",csv_bytes(d))
    save(root/"report.json",r)
    immutable(root/"report.md",text_report(r))
    checks=recount(root,dry,r)
    print("Fixtures" if dry else "Independent G16",checks,flush=True)
    if dry:
        a=r["replay"]["first"]
        checked(a["gain"]==87 and a["loss"]==81,"G15 replay mismatch")
        save(OUT/"preflight.json",dict(protocol=protocol,old_data="G15 only. Never a held-out metric.",
          raw=checks,replay_flips=a["gain"]+a["loss"],requests={k:v["all"]["requests"] for k,v in r["comparisons"].items()},
          drivers=sum(v["driver_cases"] for v in logs.values())))
    else:
        files={name:digest(root/name) for name in ("report.json","report.md","pairs.csv","engine.json",
            "geometry.json","preflight.json","fit.json","path.npz","base.npz",
            *(tag+ext for tag in TAGS for ext in (".json",".npz")))}
        save(OUT/"verified.json",dict(protocol=protocol,checks=checks,files=files))
        for n,v in r["comparisons"].items():
            a=v["all"]
            print(n,a["requests"],a["net"],a["risk"],a["lower"]["ci"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    protocol=lock()
    with TemporaryDirectory() as tmp:
        run(Path(tmp) if args.prepare else OUT,args.prepare,protocol)
