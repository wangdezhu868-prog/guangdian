"""CPU-only diagnosis of old G11 observation files. No training or policy modification."""
import csv
from hashlib import sha256
import json
import sys
from pathlib import Path
import numpy as np
from .gap import HERE,CASES,INDEX,clearance,reconstruct,ideal,require
from strategy_v2.g11_data import encode as history
from strategy_v2.g11_report import decisions
from strategy_v2.g11_design import N,FT,FORK,RECORD,OUT,SEEDS,ROOT


def digest(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def read(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def sight(delta,other,half=147.):
    """Geometric parts of mini_kernels._fov and _blocked, before stochastic misses."""
    size=np.abs(delta)
    fwd=size.max(-1)-half
    lateral=size.min(-1)
    in_cone=(fwd>0)&(lateral<=.90040404*fwd)&(fwd*fwd+lateral*lateral<=1350.**2)
    lo=np.zeros_like(fwd);hi=np.ones_like(fwd)
    for k in range(2):
        v=delta[...,k]
        fixed=other[:,None,k]
        axis=abs(v)<1.e-7
        div=np.where(axis,1.,v)
        a=(fixed-half)/div
        b=(fixed+half)/div
        lo=np.maximum(lo,np.where(axis,-np.inf,np.minimum(a,b)))
        hi=np.minimum(hi,np.where(axis,np.where(abs(fixed)>half,-np.inf,np.inf),np.maximum(a,b)))
    blocked=(lo<=hi)&(lo<1)&(hi>0)
    return in_cone&~blocked


def source(tag,raw,stored,offset):
    s=np.arange(N)%2
    require(FORK==20 and FT==8 and RECORD==12,"old clock only")
    require(not raw["trackers"].any() and np.allclose(raw["sizes"],294.),"unexpected sensor/geometry")
    idx=np.arange(N)
    live=raw["active"][0,:,FT]
    require(live.all() and raw["valid"].all(),"cannot silently change sample population")
    np.testing.assert_array_equal(s,stored["side"][offset:offset+N])
    np.testing.assert_array_equal(raw["board"],stored["board"][offset:offset+N])
    for k in ("qpos","tracks","local"):
        require((raw[k][:,:,:FT+1]==raw[k][:1,:,:FT+1]).all(),"different prefixes")
    d=history(raw)
    d["active"]=raw["active"][0][:,[FT,FT+4]]
    branches={}
    for key in ("vision","fused"):
        result=decisions(d,key)
        np.testing.assert_array_equal(result["action"],stored[key][offset:offset+N])
        branches[key]=result["action"]==2
    # Independent audit of all ten prior history slots, including both decisions.
    residual=[]
    for j,t in enumerate((FT,FT+4)):
        for k in range(5):
            at=t+k-4
            f=reconstruct(s,raw["local"][0,:,at],raw["tracks"][0,:,at])
            np.testing.assert_array_equal(f["gap"],d["hist"][:,j,k,INDEX])
            residual.append(float(f["error"].max()))
    rec=reconstruct(s,raw["local"][0,:,FT],raw["tracks"][0,:,FT])
    car=d["hist"][:,0,-1]
    q=raw["qpos"][0,:,FT].astype(float)*1000
    c=q[:,:4].reshape(N,2,2)
    own=c[idx,s];enemy=c[idx,1-s]
    p=q[:,4:].reshape(N,32,3)[:,:,:2]-own[:,None]
    eligible=raw["colors"]==(2-s[:,None])
    require((eligible.sum(1)==16).all(),"piece identifiers")
    visible=sight(p,enemy-own)
    truth=np.where(eligible,clearance(p),np.inf).min(1)
    possible=np.where(eligible&visible,clearance(p),np.inf).min(1)
    default=np.where(eligible&sight(p,enemy-own,150.),clearance(p),np.inf).min(1)
    tr=d["tr"][:,0]
    valid=(tr[:,:,2]==(1-s[:,None]))&(tr[:,:,4]>=0)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.60)
    # Deliberately wrong baselines, geometry only. No alternative models are fitted.
    def wrong(pos):
        return np.where(valid,clearance(tr[:,:,:2]-pos[:,None]),900.).min(1)
    wrongx=wrong(np.column_stack([car[:,0],car[:,20]+1000.]))
    wrongy=wrong(np.column_stack([rec["pos"][:,0],abs(car[:,20])+1000.]))
    older={}
    for ms in (5,10,35,100,160):
        v=tr.copy()
        keep=v[:,:,4]>=0
        v[:,:,4][keep]+=np.float32(ms/1000.)
        if ms==10:
            older["age_only_10ms_near"]=reconstruct(s,raw["local"][0,:,FT],v)["gap"]<100.
            confidence=tr.copy()
            confidence[:,:,5][keep]*=np.float32(np.exp(-ms/16000.))
            older["conf_only_10ms_near"]=reconstruct(s,raw["local"][0,:,FT],confidence)["gap"]<100.
        v[:,:,5][keep]*=np.float32(np.exp(-ms/16000.))
        older["extra_"+str(ms)+"ms_near"]=reconstruct(s,raw["local"][0,:,FT],v)["gap"]<100.
    rows=[]
    for i in idx:
        gap=float(rec["gap"][i])
        rows.append(dict(row=int(offset+i),domain=tag,board=int(raw["board"][i]),side=int(s[i]),
            vision_early=bool(branches["vision"][i]),fused_early=bool(branches["fused"][i]),
            referee_mm=float(truth[i]),any_visible_near=bool(possible[i]<100),
            alternate_cone150_near=bool(default[i]<100),fresh_now_near=bool(rec["current"][i]<100),
            known_count=int(rec["other_count"][i]),nearest_age_s=round(float(rec["track_age"][i]),4),
            unknown_count=int(rec["unknown"][i]),feature33_mm=gap,
            flipped_if_white_as_red=bool((wrongx[i]<100)!=(gap<100)),
            flipped_if_abs_y=bool((wrongy[i]<100)!=(gap<100)),
            estimated_pose_error_mm=float(np.linalg.norm(rec["pos"][i]-own[i])),
            **{k:bool(value[i]) for k,value in older.items()}))
    return rows,max(residual)


def stats(rows):
    n=len(rows)
    def col(k):return np.array([r[k] for r in rows])
    g=col("feature33_mm")
    y=col("referee_mm")<100.
    x=g<100.
    f=col("fresh_now_near")
    visible=col("any_visible_near")
    a=col("nearest_age_s")
    return dict(n=n,layouts=len(set(col("board"))),true_near=int(y.sum()),visible_near=int(visible.sum()),
       updated_near=int(f.sum()),feature_near=int(x.sum()),missed=int((y&~x).sum()),spurious=int((x&~y).sum()),
       old_only=int((x&~f).sum()),old_only_true=int((x&~f&y).sum()),current_true=int((f&y).sum()),
       negative=int((g<0).sum()),no_known=int((col("known_count")==0).sum()),sentinel_numeric=int((g==900.).sum()),
       wrong_x=int(col("flipped_if_white_as_red").sum()),wrong_y=int(col("flipped_if_abs_y").sum()),
       cone_only_change=int((visible!=col("alternate_cone150_near")).sum()),
       age_s_of_minimum_if_near={str(t):int((x&np.isclose(a,t)).sum()) for t in (0,.15,.3,.45,.6)},
       isolated_age_only_10ms_near=int(col("age_only_10ms_near").sum()),
       isolated_conf_only_10ms_near=int(col("conf_only_10ms_near").sum()),
       switches_from_conf_on_top_of_age=int((col("age_only_10ms_near")!=col("extra_10ms_near")).sum()),
       near_after_extra_age_ms={str(t):int(col("extra_"+str(t)+"ms_near").sum()) for t in (5,10,35,100,160)},
       group_uncertain_by_mm={str(b):int(((g-b<100)&(g+b>=100)&(col("known_count")>0)).sum()) for b in (1,3,5,10,20)},
       pose_error_median_p95_mm=np.percentile(col("estimated_pose_error_mm"),[50,95]).tolist())


def analyse():
    proof={}
    preds=OUT/"predictions.npz"
    proof[preds.name]=digest(preds)
    require(proof[preds.name]==read(OUT/"report.json")["predictions"],"wrong original decisions")
    with np.load(preds,allow_pickle=False) as z:stored=dict(z)
    rows=[]
    same=[]
    for tag in SEEDS:
        p=OUT/(tag+".npz")
        m=read(p.with_suffix(".json"))
        proof[p.name]=digest(p)
        require(m["protocol"]==digest(OUT/"plan.json") and m["digest"]==proof[p.name],"wrong archive")
        with np.load(p,allow_pickle=False) as z:
            # Use pre-action features plus shape, clock, and observation checks. No win labels.
            data={k:z[k] for k in ("tracks","local","state","cmd","qpos","colors","pressure",
                                   "active","valid","board","sizes","trackers")}
        r,e=source(tag,data,stored,len(rows))
        rows.extend(r);same.append(e)
    sets={"all":rows,"vision":[r for r in rows if r["vision_early"]],"fused":[r for r in rows if r["fused_early"]]}
    def breakdown(subset):
        report={"all":stats(subset)}
        for dom in SEEDS:
            for side in (0,1):
                q=[row for row in subset if row["domain"]==dom and row["side"]==side]
                if q:report[dom+"_"+("red","white")[side]]=stats(q)
        return report
    result=dict(archives=proof,case_sha=digest(CASES),program_sha=digest(__file__),geometry_sha=digest(HERE/"gap.py"),
                replayed_histories=len(rows)*10,max_math_residual_mm=max(same),
                synthetic=ideal(),groups={name:breakdown(v) for name,v in sets.items()})
    return rows,result


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):raise SystemExit("use --write or no options")
    evidence,report=analyse()
    if sys.argv[1:]:
        (HERE/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
        with (HERE/"evidence.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(evidence[0]))
            w.writeheader();w.writerows(evidence)
    print(json.dumps({k:v["all"] for k,v in report["groups"].items()},indent=2))
