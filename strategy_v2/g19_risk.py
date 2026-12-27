"""CPU reproduction of the Mini 294 referee, event bounds and the 309 mm prediction study.
Full rebuild: python -B -m strategy_v2.g19_risk
Offline check: python -B -m strategy_v2.g19_risk --check
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",PYTHONUTF8="1")
import numpy as np


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/g19"
SRC=ROOT/"results/fuse294_gold"
TIMES=(20,24)
NAMES=("near","forward","four_ticks","winner","warn_ever")
ROLES=("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
MM=309
DRAWS=16384
OLD_FIT="fc8bc8684a4e7683dfc5c3fe49c8a36f0168727682eb2e81f8606e26d4319ca4"
OLD_RESULT="da7a1c853bf1c03d8d8b570a00ea407455259eac39df351a1a25a95ce409adb5"
OLD_CODE="7c0ca8bcc4ccb0e0b186db3db3cf2ddfec453734e8099dc50584b835ff94fb68"


def require(test,msg):
    if not test:
        raise ValueError(msg)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text("utf-8"))


def probe():
    """Fresh isolated interpreter, no GPU. Exercise actual kernel object, no arena simulation."""
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CUDA must be hidden")
    import warp as wp
    wp.config.kernel_cache_dir=os.environ["G19_CACHE"]
    wp.config.log_level=wp.LOG_WARNING
    wp.init()
    require(wp.get_cuda_device_count()==0,"Unexpected visible GPU")
    from strategy_v2 import stable294_guarded as guarded, arena_v2 as a, mini_geometry as geo, mini_kernels as k
    base=a._referee_v2
    require(base is not k._referee_v2 and "0.315" in (ROOT/"arena_v2.py").read_text("utf8"),"Not a clean worker")
    info=guarded.install()
    require(info==read(SRC/"engine.json")==guarded.install(),"Engine drift")
    require((info["geometry"]["near_mm"],info["geometry"]["touch_mm"])==(309,296),"Geometry")
    require(geo.generated()==geo.TARGET.read_text("utf8"),"Generated code")
    require(a.ArenaV2.step.__globals__["_referee_v2"] is k._referee_v2,"Wrong referee at launch")
    require(a.ArenaV2.step.__globals__["_navigation_v2"] is k._navigation_v2 and
            a.ArenaV2.step.__globals__["_detections_v2"] is k._detections_v2,"Wrong camera")
    distances=[294,308,309,310,312,315,316]
    n=len(distances)
    def exercise(rule):
        z=lambda shape,dtype=int:wp.zeros(shape,dtype=dtype,device="cpu")
        q=np.zeros((n,100),np.float32)
        # x0=0 eliminates cancellation at the exact float32 boundary. Synthetic inputs, no physics.
        q[:,2]=np.array(distances,dtype=np.float32)/1000
        q[:,4::3]=1.5
        q[:,5::3]=1.
        v=np.zeros_like(q)
        v[:,0]=.30
        u=np.zeros((n,4),np.float32)
        u[:,0]=.35
        position=wp.array(q,dtype=float,device="cpu")
        active=z(n)
        active.fill_(1)
        flags=z((n,2,3))
        inputs=[position,wp.array(v,dtype=float,device="cpu"),wp.array(u,dtype=float,device="cpu"),
            z(n),active,z(n),z((n,12)),z(n),12000,position,z(n),z((n,2)),flags,z((n,2),float),
            z((n,2)),z((n,100),float),z((n,32)),z((n,32))]
        for _ in range(4):
            wp.launch(rule,n,inputs,device="cpu")
        return flags.numpy()[:,0].tolist()
    with wp.ScopedDevice("cpu"):
        stock=exercise(base)
        applied=exercise(a.ArenaV2.step.__globals__["_referee_v2"])
    for bound,counts in ((315,stock),(309,applied)):
        require(counts==[[4,1,0] if d<=bound else [0,0,0] for d in distances],"Wrong trigger "+str(bound))
    print("PROBE="+json.dumps(dict(engine=sha(SRC/"engine.json"),geometry=info["geometry"],distances=distances,
                                  original=stock,guarded=applied,visible_gpu=wp.get_cuda_device_count(),
                                  kernel="mini_kernels._referee_v2",generated=True,launch_binding=True)))


def cpu_probe():
    exe=os.environ.get("G19_WARP_PYTHON") or ROOT.parent/".venv-strategy-gpu/Scripts/python.exe"
    with TemporaryDirectory() as cache:
        env=dict(os.environ,G19_CACHE=cache,CUDA_VISIBLE_DEVICES="-1",PYTHONUTF8="1")
        p=subprocess.run([str(exe),"-B","-m","strategy_v2.g19_risk","--probe"],
                         cwd=ROOT.parent,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        require(p.returncode==0,p.stderr.decode("utf-8",errors="replace"))
    return json.loads(next(k[6:] for k in p.stdout.decode("utf8").splitlines() if k.startswith("PROBE=")))


if __name__ == "__main__" and "--probe" in sys.argv[1:]:
    probe()
    raise SystemExit(0)


def roll(q, live, raw, params, side, delay, mm):
    """Entry t-1 in the output denotes post-command referee tick t, t>=1."""
    n,qsteps,_=q.shape
    require(np.isin(delay,[0,1]).all(),"Delay")
    u=raw[:,:qsteps-1].copy()
    vmax,lat=params[:,1:3].T
    cap=(vmax*lat)[:,None]
    u[:,:,1]=np.clip(u[:,:,1],-cap,cap)
    u*=np.minimum(1.,vmax[:,None]/np.maximum(1e-8,np.linalg.norm(u,axis=2)))[:,:,None]
    m=delay!=0
    u[m,1:]=u[m,:-1].copy()
    u[m,0]=0.
    gap=q[:,1:,2:4]-q[:,1:,:2]
    gap[side==1]*=-1
    close=(np.abs(gap)<=np.float32(mm/1000.)).all(2)&live[:,1:]
    proj=(u*gap).sum(2)/np.maximum(1e-5,np.linalg.norm(gap,axis=2))
    forward=close&(proj>.12)
    ram_candidate=close&(proj>.30)
    return close,forward,ram_candidate


def incidents():
    """Never substitute the 315 mm proxy for the guarded kernel's event condition."""
    from strategy_v2.fuse294_gold_risk import load
    require(sha(ROOT/"fuse294_gold_risk.py")==OLD_CODE,"Old incident code")
    valid,draws,changes=load()
    lookup={(r["gold_board"],r["role"],r["side"]):r for r in changes}
    result=[]
    for tag in ("fixed","noise"):
        for arm in ("g18","ppo"):
            with np.load(SRC/(tag+"_"+arm+".npz"),allow_pickle=False) as z:
                rows=list(zip(z["board"].tolist(),z["role"].tolist(),z["side"].tolist()))
                idx=np.array([i for i,k in enumerate(rows) if k in lookup and lookup[k][arm+"_alert"]],int)
                if not len(idx):
                    continue
                raw={k:z[k][idx] for k in ("qpos","active","cmd","params","side","delay","skill")}
                close,forward,ram=roll(raw["qpos"][:,:,:4],raw["active"],raw["cmd"][:,:,0],raw["params"],
                                        raw["side"],raw["delay"],MM)
                for j,i in enumerate(idx):
                    r=lookup[rows[i]]
                    count,hang,stalemate=r["counts"]
                    require(not stalemate and 0<r[arm+"_time"]<60,"Unobserved end tick or deadlock")
                    pins=[]
                    duration=0
                    for tick,flag in enumerate(forward[j],1):
                        duration=duration+1 if flag else 0
                        if duration==4:
                            pins.append(tick)
                            duration=0
                    possible=(np.flatnonzero(ram[j])+1).tolist()
                    require(len(pins)==hang and len(possible)>=count,"Pin count or ram envelope")
                    lower=upper=400
                    if pins:
                        lower=upper=pins[0]
                    if count:
                        lower,upper=min(lower,possible[0]),min(upper,possible[-count])
                    require(20<lower<=upper<400 and .15*upper<r[arm+"_time"],"Alert order")
                    skill={int(raw["skill"][j,k-1-raw["delay"][j],0]) for k in possible+pins if lower<=k<=upper}
                    entry=r["event"]
                    require(skill==entry["acts"],"Skill attribution")
                    result.append(dict(replay=r["idx"],board=r["gold_board"],role=ROLES[r["role"]],side=r["side"],
                        flagged_arm=arm,warning=list(r["counts"]),skill=sorted(skill),other_tick=r["other"],
                        old=[entry["lo"],entry["hi"]],first=[lower,upper],pin=pins,possible=possible,
                        ppo_win=r["ppo_win"],g18_win=r["g18_win"],ppo_end=r["ppo_time"],g18_end=r["g18_time"]))
    result.sort(key=lambda r:r["replay"])
    modified=[r["replay"] for r in result if r["first"]!=r["old"]]
    require(len(result)==17 and modified==[9,19,30,37,40],"Unexpected drift")
    return result


def raw_sample(folder,tag):
    stable=folder.name=="stable294_gold"
    arm="vision" if stable else "g18"
    name=folder/(tag+"_"+arm+".npz")
    report=read(folder/"report.json")
    require(sha(folder/"report.json")==read(folder/"verified.json")["files"]["report.json"],"Report hash")
    digest=report["archive"][tag][arm]["raw"] if stable else report["proof"][tag][arm]["digest"]
    require(sha(name)==digest,"Changed history")
    if not stable:
        require(report["proof"][tag][arm]["engine"]==sha(SRC/"engine.json"),"Engine mismatch")
    else:
        ref=read(folder/"registration.json")
        original=OUT.parent/"stable294"/(tag+"_gold.json")
        require(ref["archive"][original.name]==sha(original) and
                read(original)["info"]["geometry"]==read(SRC/"engine.json")["geometry"],"Different historical geometry")
    with np.load(name,allow_pickle=False) as z:
        use=(z["route"]==20)&z["active"][:,24]
        if stable:
            use&=np.isin(z["role"],[1,2,3,4])
        idx=np.flatnonzero(use)
        require(z["valid"][idx].all(),"Invalid gold outcomes")
        side=z["side"][idx]
        loc=z["local"][idx]
        cmd=z["cmd"][idx,:36,0]
        q=z["qpos"][idx,:37,:4]
        active=z["active"][idx,:37]
        winner=z["winner"][idx]==side
        alerts=z["foul_counts"][idx,side].any(1)
        keys=dict(board=z["board"][idx],role=z["role"][idx],side=side,index=idx+1536*int(tag=="noise"),
                  noise=np.full(len(idx),int(tag=="noise")))
        for t in TIMES:
            keys["x"+str(t)]=features(loc[:,t-20:t-14],cmd[:,t-5:t],side)
        for mm,key in ((315,"old"),(MM,"y")):
            near,forward,_=roll(q,active,cmd,z["params"][idx],side,z["delay"][idx],mm)
            # t=25..36 only. Starts after 3.60 s and excludes all states at/after the first goal.
            hit=forward[:,24:36]
            four=np.lib.stride_tricks.sliding_window_view(hit,4,axis=1).all(2).any(1)
            keys[key]=np.column_stack((near[:,24:36].any(1),hit.any(1),four,winner,alerts)).astype(np.float32)
            require((keys[key][:,1:3]<=keys[key][:,:2]).all(),"Invalid target order")
        require((keys["y"]<=keys["old"]).all() and np.array_equal(keys["y"][:,3:],keys["old"][:,3:]),"Changed score")
    return keys


def join(parts):
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}


def features(local,cmd,side):
    local,cmd,side=map(np.asarray,(local,cmd,side))
    n=len(side)
    require(n>0 and local.shape==(n,6,28) and cmd.shape==(n,5,2) and side.shape==(n,),"Input shape")
    x=np.column_stack((local.reshape(n,-1),cmd.reshape(n,-1),side)).astype(np.float32)
    require(np.isin(side,[0,1]).all() and np.isfinite(x).all(),"Bad history")
    return x


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def pack(name,d):
    from io import BytesIO
    b=BytesIO()
    np.savez_compressed(b,**d)
    publish(name,b.getvalue())
    return sha(OUT/name)


def publish(name,b):
    file=OUT/name
    if file.exists():
        require(file.read_bytes()==b,"Existing result differs "+str(file))
    else:
        with file.open("xb") as f:
            f.write(b)


def serialize(d):
    return (json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")


def predict(p,x):
    """Same portable ExtraTrees evaluator as strategy_v2.g8_live."""
    require(int(p["columns"])==x.shape[1] and str(p["kind"])=="forest","Forest schema")
    rows=np.arange(len(x))[:,None]
    trees=np.arange(len(p["feature"]))[None,:]
    node=np.zeros((len(x),trees.size),int)
    for _ in range(int(p["depth"])):
        feature=p["feature"][trees,node]
        left=x[rows,np.maximum(feature,0)]<=p["threshold"][trees,node]
        node=np.where(feature<0,node,np.where(left,p["left"][trees,node],p["right"][trees,node]))
    return p["value"][trees,node].mean(1,dtype=np.float64)


class Contact309:
    """Shadow prediction only, from six local snapshots and five prior self commands."""
    def __init__(self,folder=OUT):
        root=Path(folder)
        m=read(root/"risk.json")
        require(m["mm"]==MM and tuple(m["names"])==NAMES,"Wrong estimator")
        self.models={}
        for t in TIMES:
            p=root/("risk"+str(t)+".npz")
            require(sha(p)==m["files"][p.name],"Model hash")
            self.models[t]=arrays(p)

    def query(self,t,local,cmd,side,*,live,request):
        require(t in TIMES and request==20 and live==True,"Need a live release at tick 20")
        x=features(np.asarray(local)[None],np.asarray(cmd)[None],np.array([side]))
        v=predict(self.models[t],x)[0]
        require(np.isfinite(v).all() and np.all((v>=0)&(v<=1)),"Invalid probability")
        return dict(zip(NAMES,v.tolist()))


def rebuild():
    from strategy_v2.g8_fit import fitting
    from strategy_v2.fuse294_contact import Contact
    import sklearn
    require(sha(SRC/"contact_fit.json")==OLD_FIT and sha(SRC/"contact.json")==OLD_RESULT,"Prior contact audit")
    previous=read(SRC/"contact_fit.json")
    saved=read(SRC/"contact.json")
    require(previous["code"]==sha(ROOT/"fuse294_contact.py") and saved["sample"]==sha(SRC/"contact_sample.npz"),"Prior data")
    prior=Contact()
    d=[join([raw_sample(OUT.parent/k,tag) for tag in ("fixed","noise")])
                    for k in ("stable294_gold","g18","fuse294_gold")]
    require([len(v["board"]) for v in d]==[343,217,360],"Sample counts")
    train=join(d[:2])
    test=d[-1]
    boards=np.unique(train["board"])
    require(boards.tolist()==previous["boards"] and not np.intersect1d(boards,test["board"]).size,
            "Training sites overlap or drifted")
    require(np.array_equal(train["old"].mean(0),previous["prior"]),"315 mm train counts")
    require(np.array_equal(test["old"],test["y"]),"Held-out labels differ")
    fixture=arrays(SRC/"contact_sample.npz")
    for key,v in test.items():
        require(np.array_equal(v,fixture["y" if key=="old" else key]),"Archived features or labels "+key)
    require(sha(SRC/"pairs.csv")==read(SRC/"verified.json")["files"]["pairs.csv"],"CSV")
    with (SRC/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        table=list(csv.DictReader(f))
    rows=[table[i] for i in test["index"]]
    def col(name):
        return np.array([int(r[name]) for r in rows])
    require(np.array_equal(test["board"],col("gold_board")) and np.array_equal(test["role"],col("role"))
            and np.array_equal(test["side"],col("side")) and np.all(col("route")==20),"Wrong regular join")
    test["used"]=(col("whole_valid")>0)&(col("whole_draw")>0)
    test["new"]=test["used"]&(col("whole_g18_alert")>col("whole_ppo_alert"))
    require(np.array_equal(test["used"],fixture["used"]) and np.array_equal(test["new"],fixture["new"]),"Wrong risk group")
    altered=np.flatnonzero((train["old"]!=train["y"]).any(1))
    require(len(altered)==4 and np.all(train["board"][altered]==45710036) and
            np.all(train["side"][altered]==0) and set(train["role"][altered])=={0,1,2,3},"Changed targets")
    change=(train["old"]-train["y"]).sum(0).astype(int).tolist()
    require(change==[0,0,4,0,0],"Other label changes")
    meta=dict(mm=MM,names=list(NAMES),versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
              train_boards=boards.tolist(),old_events=train["old"].sum(0).astype(int).tolist(),
              new_events=train["y"].sum(0).astype(int).tolist(),rows_changed=len(altered),
              changes=[dict(board=int(train["board"][i]),role=("ppo","br2","br3","raid")[train["role"][i]],
                            side=int(train["side"][i]),before=train["old"][i].tolist(),
                            after=train["y"][i].tolist()) for i in altered],
              old_fit=OLD_FIT,old_result=OLD_RESULT,files={},models={},
              sources={k:sha(ROOT/(k+".py")) for k in ("g19_risk","g7_fit","g8_fit","g8_live","fuse294_contact",
                        "fuse294_gold_risk","stable294_guarded","stable294_engine","mini_geometry","mini_kernels")})
    for t in TIMES:
        key=str(t)
        x=train["x"+key]
        before,e0=fitting("forest",x,train["old"])
        original=prior.models[t]
        require(set(before)==set(original) and all(np.array_equal(before[k],original[k]) for k in before),
                "Could not reproduce archived parameters")
        after,e1=fitting("forest",x,train["y"])
        test["prior"+key]=predict(before,test["x"+key])
        meta["models"][key]=dict(old_exact=True,old_max_error=e0,new_max_error=e1,
                                  changed_trees=int(sum(not np.array_equal(before["value"][i],after["value"][i])
                                                        for i in range(len(before["value"])))))
        name="risk"+key+".npz"
        meta["files"][name]=pack(name,after)
    meta["files"]["risk_sample.npz"]=pack("risk_sample.npz",test)
    return meta,test


def auc(score,labels):
    v=score[labels>0,None]-score[labels==0][None,:]
    return float(((v>0)+.5*(v==0)).mean()) if v.size else None


def stats(p,y):
    return dict(brier=((p-y)**2).mean(0).tolist(),estimated=p.mean(0).tolist(),
                auc=[auc(s,r) for s,r in zip(p.T,y.T)])


def intervals(change,board,noise):
    # Same draw order as fuse294_contact.check; keep parallel contrasts within each cluster.
    rng=np.random.default_rng(24036)
    den=np.zeros(DRAWS)
    num=np.zeros((DRAWS,change.shape[1]))
    for domain in (0,1):
        mask=noise==domain
        values,ix=np.unique(board[mask],return_inverse=True)
        if not len(values):
            continue
        picks=rng.integers(0,len(values),(DRAWS,len(values)))
        den+=np.bincount(ix)[picks].sum(1)
        for j,col in enumerate(change[mask].T):
            num[:,j]+=np.bincount(ix,weights=col)[picks].sum(1)
    q=np.percentile(num/den[:,None],[2.5,97.5],axis=0).T
    return q.reshape(-1,len(NAMES),2).tolist()


def evaluate(d,reference=False):
    p0,p1=[d["prior"+str(t)] for t in TIMES]
    m0,m1=[predict(arrays(OUT/("risk"+str(t)+".npz")),d["x"+str(t)]) for t in TIMES]
    out={}
    for name,g in (("whole",d["used"]),("four",np.isin(d["role"],[1,2,3,4])),("all",d["role"]>=0),
                   ("whole_fixed",d["used"]&(d["noise"]==0)),("whole_noise",d["used"]&(d["noise"]==1))):
        y,boards,noise=d["y"][g],d["board"][g],d["noise"][g]
        row=dict(n=len(y),boards=np.unique(boards).size,events=y.sum(0).astype(int).tolist(),
                 event_boards=[np.unique(boards[k>0]).size for k in y.T])
        for k,p in zip(("prior20","prior24","new20","new24"),(p0,p1,m0,m1)):
            row[k]=stats(p[g],y)
        changes=np.column_stack([(a[g]-y)**2-(b[g]-y)**2 for a,b in ((p1,p0),(m1,m0),(m0,p0),(m1,p1))])
        row["old_time_ci"],row["new_time_ci"],row["fit20_ci"],row["fit24_ci"]=intervals(changes,boards,noise)
        if reference and name in ("whole","four","all"):
            old=read(SRC/"contact.json")["groups"][name]
            require(row["n"]==old["n"] and row["events"]==old["events"] and
                    np.allclose(row["old_time_ci"],old["delta_ci"],atol=1e-12,rtol=0.),"Prior group or bootstrap")
            for key,oldkey in (("prior20","before"),("prior24","after")):
                for field in ("brier","auc","estimated"):
                    require(np.allclose(row[key][field],old[oldkey][field],atol=1e-12,rtol=0.),"Prior "+field)
        out[name]=row
    return out


def times(q):
    return "–".join(f"{t*.15:.2f}" for t in sorted(set(q)))


def ci(v):
    return f"[{v[0]:+.4f}, {v[1]:+.4f}]"


def pair(g,k,i):
    return f'{g["new20"][k][i]:.4f} → {g["new24"][k][i]:.4f}'


def markdown(meta):
    g=meta["groups"]["whole"]
    f=meta["groups"]["four"]
    require(g["n"]==148 and g["boards"]==43 and g["events"]==[19,18,12,73,24] and
            g["event_boards"]==[6,5,3,26,9],"Wrong cohort")
    names=["靠近","向对手推进","连续四拍推进","金球胜","整段金球有过预警"]
    s="""# Mini 294 金球预警勘误与重训

**实际执行的裁判使用 309 毫米。原时间复核误用了 300 毫米车身的 315 毫米阈值，须修正 5 局的时间。原 GPU 裁判计数、整场胜负和换线决策均不变。** 3.60 秒重看有助于排序，但新版在常规真实平局中的胜负预测改善区间包含零，连续顶推仍明显低估。保留原 PPO。

[完整复算数据](risk.json) · [复算程序](../../g19_risk.py) · [原时间表](../fuse294_gold/risk.md) · [旧 315 毫米近距预测](../fuse294_gold/反馈与否决.md) · [整场回放](../fuse294_gold/review.html)

## 实际裁判核如何核实

在隐藏 CUDA 设备的独立进程中，[guarded 入口](../../stable294_guarded.py) 先调用 [mini_geometry.install](../../mini_geometry.py) 替换原导航、检测和裁判，再调用 [stable294_engine.install](../../stable294_engine.py) 启用求解器设置。仅单独调用后者不切换裁判。两次 guarded 安装返回的整个配置均与原整场金球的 [engine.json](../fuse294_gold/engine.json) 一致。[ArenaV2.step](../../arena_v2.py) 实际查找的裁判对象与 [mini_kernels._referee_v2](../../mini_kernels.py) 为同一对象。生成的源代码也与冻结文件逐字相同。

用 Warp 的 CPU 后端直接运行替换前和替换后的两个裁判核。合成测试固定横向中心距、另一轴中心距为零，朝对手速度指令 0.35 米每秒、实际速度 0.30 米每秒，重复四拍。各格为冲撞次数 / 持续顶推次数。未做物理积分，也未启动 GPU。

| 核 | 294 mm | 308 mm | 309 mm | 310 mm | 312 mm | 315 mm | 316 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for key,title in (("original","替换前"),("guarded","实际使用")):
        s+="| "+title+" | "+" | ".join(f"{a} / {b}" for a,b,_ in meta["probe"][key])+" |\n"
    s+="""
双车中心横纵距离各不超过 309 毫米才进入这个判断。朝对手的命令投影超过 0.12 米每秒，连续四拍记一次持续顶推。冲撞还要求命令投影超过 0.30、瞬时速度投影超过 0.22 米每秒。僵持用 296 毫米，并另有双方近乎静止、仍给指令等条件。这些指标不直接判定现场违规。

## 时间表勘误

按 whole、全部配对重置筛选，使用原 1,180 局的回放编号。以下均为金球开局后的秒数。

| 回放 | 棋阵 | 常规对手 | 原首次预警 | 更正后 | 更正后持续顶推时刻 |
|---:|---:|---|---|---|---|
"""
    for r in meta["incidents"]:
        if r["old"]!=r["first"]:
            s+=f'| {r["replay"]} | {r["board"]} | {r["role"]} | {times(r["old"])} | {times(r["first"])} | {times(r["pin"])} |\n'
    s+="""
重新核对旧数据中全部 16 局新增与 1 局解除预警。每拍按限速和延迟复原指令，首球所在拍不再判接触。旧包未存瞬时速度，不能用相邻位置差代替。某局记录 k 次冲撞，则首次冲撞在首个具备距离与命令条件的拍次和倒数第 k 个候选拍次之间。再与可重建的首次持续顶推时刻取较早值。第 9、19、30 局的时间是包络，不能精确到单一拍次。

更正后仍有 11 局在 5.40 秒或之前首次触发，全部来自 3 个标准棋阵。第 12、62 局仍适合作为救回和提前进球的案例。第 1155 局 G18 在 7.245 秒已输，早于原 PPO 的 9.75 秒预警，不能称为成功避险。未改动旧结果或老包。

## 预测器复现与仅换标签的对照

复用 [原数据口径](../../fuse294_contact.py) 与 [ExtraTrees 训练实现](../../g7_fit.py)，固定 128 棵树、最大深度 6、叶节点最少 15 条、候选特征比 0.65、随机种子 7121。315 毫米版重训后，两时点的每个导出参数均与旧权重相等，原 AUC、Brier 和按阵重抽区间也全部复现。315 毫米是可单独定义的宽松近距代理，和 309 毫米仿真门槛有区别。

沿用 343 条 stable294_gold 视觉记录与 217 条 G18 记录，训练 560 条共 137 阵。只调整生成目标的近距条件，训练中唯一变化来自棋阵 45710036 的红方四种对手，连续四拍推进由 17 例变为 13 例。多输出森林共享分裂，故只改一个目标也可能影响胜负和预警输出。留出 360 条路径的五项二值结果逐条均未变化，原输入特征逐项相等。训练和留出棋阵无交集。此处对已知数据做事后复核，没有独立新增胜率证据。

两种模型只用最近六拍相机与本车局部状态、前五拍自方指令和执色，分别截至金球 3.00 和 3.60 秒。均仅对第 3.00 秒实际换线且 3.60 秒仍在场的记录有效。未来 12 拍取 3.75 至 5.40 秒仍在场的观测，连续四拍从窗口内开始计算，可能漏掉跨窗口顶推。“整段金球有过预警”包括 3.60 秒以前的事件，不能理解为纯未来风险。

### whole 打平后实际早换线的 148 局

43 个棋阵，95% 区间按物理条件分层、以棋阵为单位配对重抽 16,384 次。Brier 是概率与二值结果的均方误差，越小越好。AUC 越大，排序越好。区间为同一 309 毫米目标下 3.60 秒 Brier 减去 3.00 秒 Brier。

| 目标 | 事件数 / 涉及阵数 | 两时点 AUC | 两时点 Brier | Brier 变化 95% 区间 |
|---|---:|---:|---:|---:|
"""
    for j,title in enumerate(names):
        s+=f'| {title} | {g["events"][j]} / {g["event_boards"][j]} | {pair(g,"auc",j)} | {pair(g,"brier",j)} | {ci(g["new_time_ci"][j])} |\n'
    s+="""
### 同一批历史路径，第 3.60 秒旧版与新版比较

| 目标 | 实际比例 | 旧 → 新平均预估 | 旧 → 新 Brier | 新减旧 95% 区间 |
|---|---:|---:|---:|---:|
"""
    for j,title in enumerate(names):
        s+=f'| {title} | {g["events"][j]/g["n"]:.2%} | {g["prior24"]["estimated"][j]:.2%} → {g["new24"]["estimated"][j]:.2%} | {g["prior24"]["brier"][j]:.4f} → {g["new24"]["brier"][j]:.4f} | {ci(g["fit24_ci"][j])} |\n'
    s+=f"""
- 连续四拍推进实际 12 / 148，仅 3 阵。第 3.60 秒新版均值仅 {g["new24"]["estimated"][2]:.2%}，仍大幅低估。16 局整场新增预警中，11 局符合窗口内连续四拍推进，其余 5 局首次预警晚于 5.40 秒。
- 132 条标准物理路径中有 12 条连续四拍推进，16 条扰动物理路径中没有这类正例，却有 6 条整段金球预警。仅凭这个短窗口无法保证后半程安全。
- 若只取四个不同金球控制器的 184 条早换线路径，新版胜负 Brier 为 {pair(f,"brier",3)}，变化区间 {ci(f["new_time_ci"][3])}。该组与 whole 重叠，不能当作另一次验证。所有区间都固定训练好的模型，未包含训练样本稀少带来的不确定性。
- 修正门槛后 3.60 秒五个 Brier 点估计都变差。上述多项比较仅用于诊断，同时保留原始结果。继续研究后续动作时，应直接比较同一起点的完整干预路径。

## 本地复算

"""
    s+=("仅用 NumPy 可复算全部留出记录和两个单车观察器。完整工程另可重建裁判验证、训练与时间复核。第一条指令支持离线小包，第二条需工程原始数据、scikit-learn 和已安装 Warp 的项目环境。\n\n"
        +chr(96)*3+"powershell\npython -B -m strategy_v2.g19_risk --check\npython -B -m strategy_v2.g19_risk\n"+chr(96)*3+
        "\n\n只读观察器 "+chr(96)+"Contact309().query(t, local, cmd, side, live=True, request=20)"+chr(96)+
        " 的 t 取 20 或 24。local 为 6×28、cmd 为 5×2，side 为红 0、白 1。要求历史连续并已确认前述换线。观察器不发电机指令，不代替现场安全控制。\n")
    return s.encode("utf-8")


def verify():
    m=read(OUT/"risk.json")
    require(m["sources"]["g19_risk"]==sha(__file__),"Changed observer")
    for name,h in m["files"].items():
        require(sha(OUT/name)==h,"Changed "+name)
    require((OUT/"risk.md").read_bytes()==markdown(m),"Text drift")
    d=arrays(OUT/"risk_sample.npz")
    require(not np.intersect1d(m["train_boards"],d["board"]).size,"Data leakage")
    require(np.array_equal(d["y"],d["old"]) and tuple(d["y"][d["new"]].sum(0).tolist())==(11,11,11,13,16),"Held-out labels")
    fresh=evaluate(d)
    for key,x in fresh.items():
        for field,val in x.items():
            prev=m["groups"][key][field]
            if isinstance(val,dict):
                for k,z in val.items():
                    require(np.allclose(np.asarray(z,float),np.asarray(prev[k],float),rtol=0.,atol=1e-10,equal_nan=True),"Stat "+k)
            else:
                require(np.allclose(val,prev,rtol=0.,atol=1e-10),"Summary "+field)
    model=Contact309()
    n=0
    for t in TIMES:
        x=d["x"+str(t)]
        y=predict(model.models[t],x)
        for row,expected in zip(x,y):
            seen=model.query(t,row[:168].reshape(6,28),row[168:178].reshape(5,2),int(row[-1]),live=True,request=20)
            require(np.array_equal(list(seen.values()),expected),"Single observer mismatch")
            n+=1
        for query in ((t,False,20),(t,True,24),(32,True,20)):
            try:
                model.query(query[0],x[0,:168].reshape(6,28),x[0,168:178].reshape(5,2),0,live=query[1],request=query[2])
            except ValueError:
                continue
            raise RuntimeError("Invalid history accepted")
    print("Checked",n,"single forecasts, paired groups",len(fresh),"and hashes at",MM,"mm.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if not args.check:
        OUT.mkdir(exist_ok=True)
        proof=cpu_probe()
        print("Guarded CPU kernel verified. CUDA devices visible",proof["visible_gpu"],flush=True)
        records=incidents()
        m,d=rebuild()
        m.update(probe=proof,incidents=records,groups=evaluate(d,reference=True))
        publish("risk.json",serialize(m))
        publish("risk.md",markdown(m))
    verify()


if __name__=="__main__":
    main()
