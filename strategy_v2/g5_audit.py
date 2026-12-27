"""Recompute all G5 metrics on CPU, including preprocessing/forecast parity and null drift."""
import numpy as np

from strategy_v2.g5_fit import OUT,ROOT,read,digest,load_policy
from strategy_v2.g5_probe import report as probe_report,forecast,SLOTS,dataset
from strategy_v2.g5_repeat import DEST,BLOCKS,null,report as repeat_report
from strategy_v2.g5_report import batch,stage,need,save
from strategy_v2.g5_watch import GoldWatch


def attribution(ds):
    use=np.stack([r["keep"] for r in ds])
    p,t,c,e,x=[np.stack([d[key] for d in ds],1) for key in ("p","time","push","eligible","x")]
    out={}
    for name,k in (("committed",c[1]>0),("not_committed",c[1]==0)):
        m=k & use[...,None]
        out[name]=dict(n=int(m.sum()),only_candidate_wins=int((m&(p[1]==1.)&(p[0]!=1.)).sum()),
            only_ppo_wins=int((m&(p[0]==1.)&(p[1]!=1.)).sum()),
            result_diff=int(((p[1]!=p[0])&m).sum()),time_diff=int(((t[1]!=t[0])&m).sum()))
    pose_delta=abs(x[1,:,0,:,:,:,:2]-x[0,:,0,:,:,:,:2]).max(-1)
    out["pre_intervention"]=dict(eligibility_diff=int((e[1]!=e[0])[use].sum()),
         pose_offset_max_axis_gt_10_mm=int((pose_delta[use]>10).sum()),
         local_vector_identical=int(((x[0,:,0]==x[1,:,0]).all(-1))[use].sum()))
    for j,tag in enumerate(("ppo","candidate")):
        cells=out[tag]={}
        for low,high in ((0,5),(5,6),(6,8),(8,60)):
            m=(t[j]>low)&(t[j]<=high)&use[...,None]
            cells[f"{low}-{high}"]=dict(wins=int((m&(p[j]==1.)).sum()),losses=int((m&(p[j]==0.)).sum()))
    return out


def check_live(rows):
    observer=GoldWatch()
    params=read(OUT/"probe.json")
    out={}
    for t,i in SLOTS.items():
        x,*_=dataset(rows,i)
        ref=forecast(x,params["models"][t]["full"])
        pred=[observer.predict(float(t),z) for z in x]
        actual=np.array([[r["own_first"],r["rival_first"],r["unresolved"]] for r in pred])
        err=float(np.abs(ref-actual).max())
        need(err<=1e-9 and np.allclose(actual.sum(1),1.),"Onboard parity")
        out[t]=dict(n=len(x),maximum_abs_error=err)
    return out


def run():
    tr,a=stage("train")
    cf,b=stage("confirm")
    need(read(OUT/"train"/"summary.json")==a and read(OUT/"confirm"/"summary.json")==b,"Saved summaries")
    repeat_report()
    probe_report()
    repeat={}
    for arm,model in (("gate",load_policy()),("null",null)):
        repeat[arm]=[batch(DEST/(arm+"_"+k+".json"),seed,dr,model) for k,seed,dr in BLOCKS]
    for i in range(len(BLOCKS)):
        u=repeat["gate"][i]
        v=repeat["null"][i]
        k=u["keep"]&v["keep"]
        u["keep"]=k
        v["keep"]=k
        need(np.array_equal(u["boards"],v["boards"]),"Mismatched repeat schedules")
    families={"train":tr,"confirm":cf,"repeat_gate":repeat["gate"],"repeat_null":repeat["null"]}
    unique=set()
    for key,rows in families.items():
        if key!="repeat_null":
            for r in rows:
                boards=set(r["boards"].ravel().tolist())
                need(not (boards & unique),"Layout intersection")
                unique.update(boards)
    raw=[t for rows in families.values() for t in rows]
    files=[p for p in OUT.rglob("*.json") if p.name!="audit.json"]
    files+=list(ROOT.glob("g5_*.py"))+list((ROOT/"tests").glob("test_g5*.py"))
    info=dict(unique_seeds=len(unique),valid=sum(t["valid"] for t in raw),total=len(raw)*480,
        seconds=round(sum(t["seconds"] for t in raw),1),max_warp_mib=max(t["warp"] for t in raw),
        max_torch_mib=max(t["torch"] for t in raw),by_intervention={k:attribution(d) for k,d in families.items()},
        onboard_parity=check_live(cf),repeat_onboard_parity=check_live(repeat["null"]),
        hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)})
    save(OUT/"audit.json",info)
    print(info["valid"],info["total"],info["seconds"],info["by_intervention"]["confirm"])


if __name__=="__main__":
    run()
