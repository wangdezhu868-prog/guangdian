"""Independent G16 verification. Read raw arrays, not the G16 selector or summary implementation."""
from pathlib import Path
from importlib import metadata
import csv
import hashlib
import io
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT/"results"/"g15"
OUT=ROOT/"results"/"g16"
RIVALS=("ppo","br2","br3","raid","buzzer")
TAGS=("main_A","main_B","random_A","random_B")
ARMS=("ppo","repeat","race","late")
MODES=("robust","mean","no_risk_gate","no_path","vision","keep","extra","late","race")
OBS=tuple(range(12,47))+tuple(range(48,101,2))
TRIALS=16384
BOOT=240129


def check(ok,name):
    if not ok:
        raise ValueError(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def engine_files(engine):
    """Verify patched solver source using package metadata only. Never import a GPU module."""
    cfg=engine["settings"]
    checked={}
    for key,expected in cfg.get("modules",{}).items():
        check(key.isidentifier(),"Invalid engine module")
        checked[key]=sha(ROOT/(key+".py"))
        check(checked[key]==expected,key)
    for key,file in (("source","stable294.py"),("arena","arena_v2.py")):
        if key in cfg:
            checked[key]=sha(ROOT/file)
            check(checked[key]==cfg[key],file)
    for pkg,expected in cfg.get("versions",{}).items():
        checked[pkg]=metadata.version(pkg)
        check(checked[pkg]==expected,pkg)
    for name in ("solver","constraint"):
        if name in cfg:
            p=metadata.distribution("mujoco-warp").locate_file("mujoco_warp/_src/"+name+".py")
            checked[name]=sha(p)
            check(checked[name]==cfg[name],name)
    return checked


def any_other(a):
    return np.any(a,axis=tuple(range(2,a.ndim))) if a.ndim>2 else a


def bitwise_diff(x):
    a,b=(np.ascontiguousarray(y).view(np.uint8).reshape(len(y),-1) for y in x[:2])
    return (a!=b).any(1)


def drift(z):
    """Disagreement at every logged tick, including sub-mm differences. Align by shared world."""
    compare={}
    bits={}
    for k,late in (("qpos","later_q"),("active","later_live"),("cmd","later_cmd"),("skills","later_skill")):
        x=np.concatenate((z[k][:2],z[late][:2]),axis=2)
        check(x.shape[2]==len(OBS) and np.isfinite(x).all(),k)
        compare[k]=any_other(x[0]!=x[1])
        bits[k]=bitwise_diff(x)
    result={}
    for key,b in compare.items():
        result[key]=b.any(1)
        result[key+"_bits"]=bits[key]
        result[key+"_first"]=np.where(b.any(1),np.asarray(OBS)[b.argmax(1)],-1)
    for key in ("settled_q","winner","gold_time","score","gold_mask","foul_counts","local","tracks","contact","pressure"):
        x=z[key][:2]
        result[key]=(x[0]!=x[1]).reshape(len(x[0]),-1).any(1)
        result[key+"_bits"]=bitwise_diff(x)
    result["physical_bits"]=np.logical_or.reduce([result[k+"_bits"] for k in ("qpos","settled_q","cmd","skills","active")])
    result["recorded_bits"]=np.logical_or.reduce([v for k,v in result.items() if k.endswith("_bits")])
    result["pressure_abs"] = abs(z["pressure"][0]-z["pressure"][1]).reshape(len(z["board"]),-1).max(1)
    q=np.concatenate((z["qpos"][:2],z["later_q"][:2]),axis=2)
    live=np.concatenate((z["active"][:2],z["later_live"][:2]),axis=2).all(0)
    # Compare coordinates only while both trajectories are alive. Never compare angles to distances.
    dx=q[0]-q[1]
    cars=np.hypot(dx[:,:,0:4:2],dx[:,:,1:4:2])
    discs=np.hypot(dx[:,:,4::3],dx[:,:,5::3])
    for key,m in (("car_mm",cars),("disc_mm",discs)):
        result[key]=1000.*np.where(live[:,:,None],m,0.).max((1,2))
    return result


def events(z):
    q=z["settled_q"]
    x,y=q[:,:,4::3],q[:,:,5::3]
    colors=z["colors"][None]
    ok=(y>.7335)&(y<1.2665)
    red=ok&(colors==1)&(x>.0335)&(x<.3665)
    white=ok&(colors==2)&(x>2.6335)&(x<2.9665)
    score=np.stack([(q*z["values"][None]).sum(2) for q in (red,white)],2)
    valid=z["valid"].astype(bool)
    check(np.array_equal(score[valid],z["score"][valid]),"Geometry score")
    mask=(score[:,:,0]>0).astype(int)+(score[:,:,1]>0).astype(int)*2
    winner=np.where(mask==1,0,np.where(mask==2,1,-1))
    check(np.array_equal(mask[valid],z["gold_mask"][valid]) and
          np.array_equal(winner[valid],z["winner"][valid]),"Winner")
    check(np.array_equal((z["gold_time"]>0)[valid],(mask>0)[valid]),"Time")
    side=z["side"]
    win=(z["winner"].T==side[:,None]).astype(int)
    risk=(z["foul_counts"][:,np.arange(len(side)),side].sum(2)>0).T.astype(int)
    return win,risk


def get_records(target,dry,rows,report):
    archive=OLD if dry else OUT
    first=30710000 if dry else 31710000
    invalid=set()
    arrays=[]
    ids=[]
    for j,tag in enumerate(TAGS):
        f=archive/(tag+".npz")
        log=read(f.with_suffix(".json"))
        check(log["digest"]==sha(f) and log["seed"]==first and log["tag"]==tag,"Wrong experiment")
        check(report["batches"][tag]["meta"]==log,"Different raw manifest")
        if not dry:
            check(log["engine"]==sha(OUT/"engine.json") and log["protocol"]==sha(OUT/"plan.json"),"Changed engine")
        with np.load(f,allow_pickle=False) as a:
            z=dict(a)
        w,r=events(z)
        s=z["side"]
        valid=z["valid"].astype(bool)
        check(np.array_equal(valid,z["health"]==0),"Invalid solver health")
        invalid.update(z["board"][~valid.all(0)])
        data=drift(z)
        data.update(win=w,risk=r,board=z["board"],side=s,opponent=z["opponent"],domain=z["domain"],mirror=z["orientation"],
                    speed=np.linalg.norm(z["cmd"][2,:,8,0]-z["cmd"][0,:,8,0],axis=1)>.05,
                    flip=w[:,0]!=w[:,1],flag=r[:,0]!=r[:,1],time=z["gold_time"].T)
        subset=rows[j*480:(j+1)*480]
        check(len(subset)==480,"Missing rows")
        for i,row in enumerate(subset):
            check(int(row["board"])==z["board"][i]==first+(i//2)%48 and int(row["side"])==s[i]==i%2,"Role")
            check(row["domain"]+"_"+row["mirror"]==tag and row["opponent"]==RIVALS[i//96],"Domain or opponent")
            check(z["domain"][i]==j//2 and z["orientation"][i]==j%2 and z["opponent"][i]==i//96,"Raw domain")
            for arm,k in enumerate(ARMS):
                check(int(row[k+"_win"])==w[i,arm] and int(row[k+"_flag"])==r[i,arm],"Label")
                check(float(row[k+"_seconds"])==float(z["gold_time"][arm,i]),"Event timestamp")
        for mode in MODES:
            a=np.array([ARMS.index(row[mode+"_arm"]) for row in subset])
            check(np.isin(a,[0,2,3]).all(),"Invalid action")
            check(all(z["override"][arm,a==arm,t].all() for arm,t in ((2,8),(3,12))),"Absent intervention")
            data[mode]=a
        # Reconstruct strict policy eligibility from the original CSV, and check early control timing.
        h=np.array([int(row["legal"]) and float(row["pred_lower"])>.02 and float(row["pred_risk"])<=0. for row in subset])
        check(np.array_equal(data["robust"],h*2),"Wrong margin")
        check(np.array_equal(data["race"],np.array([int(r["legal"]) for r in subset])*2),"Eligibility")
        for k in ("qpos","tracks","local","active"):
            check((z[k][:,:,:9]==z[k][:1,:,:9]).all() and (z[k][[0,1,3],:,:13]==z[k][:1,:,:13]).all(),"Prefix "+k)
        check(np.array_equal(z["cmd"][0,:,:12],z["cmd"][1,:,:12]),"PPO prefix")
        arrays.append(data)
        ids.append(tag)
    d={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    d["include"]=~np.isin(d["board"],list(invalid))
    check(np.array_equal(d["include"],[int(r["included"]) for r in rows]),"Exclusion mismatch")
    check(len(set(d["board"]))==48 and len(rows)==1920,"Incomplete starts")
    return d


def groups(d):
    pool={"all":np.ones(len(d["board"]),bool),"strong":d["opponent"]>=3}
    for key,names,prefix in (("side",("red","white"),""),("domain",("main","random"),""),
                             ("mirror",("A","B"),""),("opponent",RIVALS,"op_")):
        for j,n in enumerate(names):
            pool[prefix+n]=d[key]==j
    for m in ("A","B"):
        for s in ("red","white"):
            pool[m+"_"+s]=pool[m]&pool[s]
    return {key:mask&d["include"] for key,mask in pool.items()}


def receipt(d,group):
    out={}
    for k,use in group.items():
        r=out[k]=dict(n=int(use.sum()),layouts=len(set(d["board"][use])))
        for f in ("flip","flag","winner","score","gold_time","foul_counts","active","qpos","cmd","skills","settled_q",
                  "local","tracks","pressure","contact","physical_bits","recorded_bits","qpos_bits","cmd_bits","settled_q_bits"):
            r[f]=int(d[f][use].sum())
        for f in ("qpos","cmd"):
            first,counts=np.unique(d[f+"_first"][use&d[f]],return_counts=True)
            r[f+"_first"]={str(int(t)):int(v) for t,v in zip(first,counts)}
        for f in ("car_mm","disc_mm"):
            r[f+"_max"]=round(float(d[f][use].max()),8)
            r[f+"_above_1mm"]=int(((d[f]>1.)&use).sum())
        r["max_pressure_abs"]=float(d["pressure_abs"][use].max())
    return out


def ci_vectors(matrix,board,mask,draw):
    ids=np.unique(board[mask])
    check(all(int((mask&(board==i)).sum())==40 for i in ids),"Broken bootstrap unit")
    data=np.array([matrix[mask&(board==i)].mean(0) for i in ids])
    return np.percentile(data[draw].mean(1)*100.,[2.5,97.5],axis=0).T


def verify_pairs(d,report):
    g=groups(d)
    mask=g["all"]
    count=len(set(d["board"][mask]))
    draw=np.random.default_rng(BOOT).integers(0,count,(TRIALS,count))
    verified={}
    controls={}
    for name in MODES:
        act=d[name]
        i=np.arange(len(act))
        on=act!=0
        w=d["win"][i,act]
        r=d["risk"][i,act]
        dw=np.where(on[:,None],w[:,None]-d["win"][:,:2],0)
        dr=np.where(on[:,None],r[:,None]-d["risk"][:,:2],0)
        low=np.minimum(dw[:,0],dw[:,1])
        high=np.maximum(dr[:,0],dr[:,1])
        all_stats=report["comparisons"][name]
        for key,use in g.items():
            ref=all_stats[key]
            check(ref["n"]==int(use.sum()) and int(on[use].sum())==ref["requests"],"Group totals")
            check(int(((act==2)&d["speed"]&use).sum())==ref["speed_changed"],"Executed speed")
            check(dw[use].sum(0).tolist()==ref["net"] and dr[use].sum(0).tolist()==ref["risk"],"Contrast")
            check(int(low[use].sum())==ref["lower"]["delta"] and int(high[use].sum())==ref["upper_risk"],"Per-start bound")
            check(int((low[use]>0).sum())==ref["gain_both"] and int((low[use]<0).sum())==ref["loss_either"],"Flip counts")
        mat=np.column_stack([low,dw,dw.mean(1),high])
        ci=ci_vectors(mat,d["board"],mask,draw)
        for j,key in enumerate(("lower","first","repeat","mean","worst_flags")):
            ref=all_stats["all"][key]
            check(np.allclose(ci[j],ref["ci"],rtol=0,atol=.000051),"Interval "+key)
            check(abs(100.*mat[mask,j].mean()-ref["pp"])<.000051,"Mean "+key)
        verified[name]=dict(wins=int(w[mask].sum()),flags=int(r[mask].sum()),
            request_replay_flips=int((on&mask&d["flip"]).sum()),lower=int(low[mask].sum()),
            lower_ci=ci[0].round(4).tolist(),upper_flags=int(high[mask].sum()))
        controls[name]=(w,r)
    cmp={}
    for other in ("mean","no_path","no_risk_gate","vision","keep","extra"):
        # Differences between realized selectors use the same first PPO wherever they pass.
        w,r=controls["robust"]
        a,b=controls[other]
        mat=np.column_stack((w-a,r-b))
        ci=ci_vectors(mat,d["board"],mask,draw)
        cmp[other]=dict(changed=int(((d["robust"]!=d[other])&mask).sum()),
           net=int(mat[mask,0].sum()),flags=int(mat[mask,1].sum()),
           ci=ci[0].round(4).tolist(),flag_ci=ci[1].round(4).tolist())
    stability=receipt(d,g)
    first=stability["all"]
    exp=report["replay"]
    for f,key in (("qpos","path_changed"),("gold_time","time_changed"),("settled_q","final_changed"),
                  ("cmd","command_changed"),("flag","flag_changed")):
        check(first[f]==exp[key],"Replay measure "+f)
    check(first["flip"]==exp["first"]["gain"]+exp["first"]["loss"],"Pure-win drift")
    return dict(verified=verified,replay=stability,robust_minus=cmp,layouts=count)


def csv_drift(d):
    buff=io.StringIO(newline="")
    for i,b in enumerate(d["board"]):
        row=dict(board=b,mode=("main","random")[d["domain"][i]],mirror="AB"[d["mirror"][i]],side=d["side"][i],
                 opponent=RIVALS[d["opponent"][i]],included=int(d["include"][i]))
        for k in ("flip","flag","winner","score","gold_time","foul_counts","active","qpos","qpos_first","cmd","cmd_first",
                  "skills","settled_q","local","tracks","contact","pressure","physical_bits","recorded_bits"):
            row[k]=int(d[k][i])
        for k in ("car_mm","disc_mm"):
            row[k]=float(d[k][i])
        if i==0:
            writer=csv.DictWriter(buff,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    return buff.getvalue().encode("utf-8-sig")


def audit(target,dry=False):
    report=read(target/"report.json")
    check(report["fixture"]==dry,"Fixture mismatch")
    engine={}
    if not dry:
        seal=read(OUT/"verified.json")
        check(seal["protocol"]==report["protocol"]==sha(OUT/"plan.json"),"Locked protocol")
        for k,h in seal["files"].items():
            check(sha(OUT/k)==h,k)
        check(report["engine"]==read(OUT/"engine.json"),"Engine status")
        engine=engine_files(report["engine"])
    with (target/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    d=get_records(target,dry,rows,report)
    result=verify_pairs(d,report)
    result.update(engine=engine,fixture=dry,source=sha(__file__),protocol=report["protocol"],
                 pairs=sha(target/"pairs.csv"),report=sha(target/"report.json"))
    return result,d,rows,report


def historical():
    """Historical G15 context only. It uses different seeds, so do not subtract as a paired effect."""
    chunks=[]
    invalid=set()
    stamp=read(OLD/"verified.json")
    for tag in TAGS:
        check(sha(OLD/(tag+".json"))==stamp["proof"]["archive"][tag],"Historical manifest")
        log=read(OLD/(tag+".json"))
        p=OLD/(tag+".npz")
        check(sha(p)==log["digest"],"Historical archive")
        with np.load(p,allow_pickle=False) as f:
            z=dict(f)
        w,r=events(z)
        invalid.update(z["board"][~z["valid"].all(0)])
        data=drift(z)
        data.update(flip=w[:,0]!=w[:,1],flag=r[:,0]!=r[:,1],board=z["board"],domain=z["domain"],
                    side=z["side"],mirror=z["orientation"],opponent=z["opponent"])
        chunks.append(data)
    d={k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    d["include"]=~np.isin(d["board"],list(invalid))
    return receipt(d,groups(d))
