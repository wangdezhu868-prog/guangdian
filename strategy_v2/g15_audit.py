"""Raw G15 identity, causal observation, complete-cluster and intervention checks. CPU only."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from strategy_v2.g15_plan import (ROOT,OUT,G12,BASE,SEEDS,N,SHAPE,ARMS,LAYOUTS,FT,END,RECORD,OLD_BASE,
                                  lock,digest,save,read,checked,NAMES)
from strategy_v2.g12_audit import before,transforms,score_audit
from strategy_v2.g11_data import assemble
from strategy_v2.g11_report import decisions
from strategy_v2.g15_live import Driver, TIMES, predict, actions
from strategy_v2.g15_extra import Expanded,expanded_value,expanded_action


def validate(z,tag,seed):
    n=END-RECORD+1
    checked(z["sizes"].shape==(2,2) and np.allclose(z["sizes"],294.),"Plate size")
    checked(z["trackers"].shape==(N,2) and not z["trackers"].any(),"Noncamera opponent")
    checked(z["dr"].shape[0]==LAYOUTS and np.isfinite(z["dr"]).all(),"Physics")
    checked(np.array_equal(z["board"].reshape(SHAPE),np.broadcast_to(seed+np.arange(LAYOUTS)[None,:,None],SHAPE)),"Board IDs")
    before(z,tag)
    w,valid,time=z["winner"],z["valid"].astype(bool),z["gold_time"]
    checked(valid.shape==(4,N) and np.array_equal(valid,z["health"]==0),"Solver health")
    checked(np.isin(w[valid],[-1,0,1]).all() and ((time>=0)&(time<=60.0001)).all(),"Outcomes")
    touched=z["score"]>0
    computed=np.where(touched.sum(2)==1,touched.argmax(2),-1)
    checked(np.array_equal(computed[valid],w[valid]) and np.array_equal((time>0)[valid],touched.any(2)[valid]),"First score")
    live=z["active"]
    frame=np.arange(RECORD,END+1)*.15
    expected=(time[:,:,None]>frame+.0005)|(time[:,:,None]==0.)
    checked(live.shape==(4,N,n) and live.dtype==np.bool_ and np.array_equal(live[valid],expected[valid]),"After goal")
    for key,cols in (("local",(28,)),("tracks",(32,6)),("cmd",(2,2)),("skills",(2,)),("qpos",(100,)),
                      ("contact",(2,32)),("pressure",(2,4,3))):
        checked(z[key].shape==(4,N,n,*cols) and np.isfinite(z[key]).all(),"Telemetry "+key)
    checked(not z["local"][~live].any() and not z["cmd"][~live].any(),"Post-game control")
    checked(np.isin(z["colors"],[1,2]).all(),"Colors")
    st=z["state"]
    common=[0,1,3]
    checked(st.shape==(4,N,2,6) and np.isfinite(st).all(),"Planner shape")
    checked((st[:,:,0]==st[:1,:,0]).all() and (st[common]==st[:1]).all(),"Planner prefix")
    checked(len(set(z["prefix"][common]))==1,"Different late snapshots")
    for key in ("local","tracks","qpos","active","contact","pressure"):
        block=z[key]
        checked((block[:,:,:FT+1]==block[:1,:,:FT+1]).all(),"Early prefix "+key)
        checked((block[common,:,:FT+5]==block[:1,:,:FT+5]).all(),"Late prefix "+key)
    for a in range(4):
        j=FT if a==2 else FT+4
        for key in ("cmd","skills"):
            checked(np.array_equal(z[key][a,:,:j],z[key][0,:,:j]),"Before intervention "+key)
            checked(np.array_equal(z[key][a,:,j,1],z[key][0,:,j,1]),"Contemporaneous response "+key)
        expected=np.zeros((N,n),np.int8)
        if a in (2,3):
            eta=st[0,:,a-2,:3]
            chosen=np.array((0,2,10))[eta.argmin(1)]
            on=live[a,:,j]&(eta.min(1)<1.e4)
            expected[on,j]=1
            checked(np.array_equal(chosen[on],z["skills"][a,on,j,0]),"Fastest legal skill not executed")
        checked(np.array_equal(z["override"][a],expected),"Unexpected override")
        off=expected[:,j]==0
        checked(np.array_equal(z["cmd"][a,off,j,0],z["cmd"][0,off,j,0]),"Nonrequest motion")
    checked(z["foul_counts"].shape==(4,N,2,3) and (z["foul_counts"]>=0).all(),"Flags")
    score_audit(z)
    return valid.all(0)


def load_raw(tag,dry,protocol):
    root=G12 if dry else OUT
    path=root/(tag+".npz")
    m=read(path.with_suffix(".json"))
    seed=OLD_BASE if dry else BASE
    required=digest(G12/"plan.json") if dry else protocol
    checked(m["protocol"]==required and m["tag"]==tag and m["seed"]==seed,"Wrong registry or key")
    checked(m["digest"]==digest(path),"Bad raw hash")
    geometry=read(root/"geometry.json")
    checked(geometry["full_width_mm"]==[294,294] and geometry["shape"]=="box294","Geometry manifest")
    for name,h in geometry["sources"].items():
        checked(digest(ROOT.parent/name)==h,"Geometry code "+name)
    with np.load(path,allow_pickle=False) as file:
        z=dict(file)
    valid=validate(z,tag,seed)
    return z,valid,m


def choices(d):
    a=Driver()
    b=Expanded()
    values=[]
    allowed=[]
    for j,t in enumerate(TIMES):
        args=d["hist"][:,j],d["tr"][:,j],d["st"][:,j],d["side"]
        values.append(a.cam.features(t,*args,d["active"][:,j]))
        _,legal,held,_,_=a.cam.describe(*args,None,"vision")
        allowed.append(legal&~held&d["active"][:,j])
    x,early,_=values[0]
    late=values[1][1]
    raw=predict(x,a.model)[:,0]
    broad=expanded_value(x,b.extra)
    vis,keep=actions(early,late,raw,a.cutoff)
    extra=expanded_action(allowed[0],late,broad,b.limit)
    ref=decisions(d,"vision")
    checked(np.array_equal(vis,ref["action"]),"Visual policy changed")
    arms=dict(ppo=np.zeros_like(vis),repeat=np.ones_like(vis),vision=vis,keep=keep,extra=extra)
    for key in ("vision","keep","extra"):
        checked(not ((arms[key]==2)&~allowed[0]).any(),"Illegal early branch")
        checked(not ((arms[key]==3)&~allowed[1]).any(),"Illegal delayed branch")
    info=dict(proposed=early,eligible=allowed[0],late=late,keep_score=raw,extra_score=broad,
              vision_score=x[:,-1],fast20=values[0][2],fast24=values[1][2])
    return arms,info


def observe(z,i,driver):
    driver.reset()
    for j,t in enumerate(TIMES):
        k=t-RECORD
        if not z["active"][0,i,k]:
            return 0
        args=(t,z["local"][0,i,k-5:k+1],z["tracks"][0,i,k-5:k+1],z["cmd"][0,i,k-5:k,0],
              int(z["side"][i]),z["state"][0,i,j])
        r=driver.advise(*args)
        if r["skill"] is not None:
            checked(z["skills"][j+2,i,k,0]==r["skill"],"Driver uses different action from branch")
            return j+2
    return 0


def acceptance(z,arms):
    checked_count={}
    for key,driver in (("keep",Driver()),("extra",Expanded())):
        ids=set()
        for s in (0,1):
            for mask in (arms[key]==0,arms[key]==2,arms[key]==3,arms[key]!=arms["vision"]):
                ids.update(np.flatnonzero((z["side"]==s)&mask)[:3].tolist())
        for i in sorted(ids):
            checked(observe(z,i,driver)==arms[key][i],"Live vs batch mismatch")
        checked_count[key]=len(ids)
    return checked_count


def evaluate(dry,protocol):
    rows=[]
    meta={}
    snap={}
    for tag in SEEDS:
        z,valid,m=load_raw(tag,dry,protocol)
        d=assemble(z,valid,tag.startswith("random"))
        d.update(orientation=z["orientation"],delay=z["delay"],time=z["gold_time"].T,
                 movement=np.stack([np.linalg.norm(z["cmd"][a,:,t,0]-z["cmd"][0,:,t,0],axis=1)>.05
                                    for a,t in ((2,FT),(3,FT+4))],1))
        snap[tag]={k:z[k] for k in ("q0","colors","values","params","delay")}
        arms,_=choices(d)
        meta[tag]=dict(manifest=m,valid=int(valid.sum()),single_car_checked=acceptance(z,arms))
        rows.append(d)
    transforms(snap)
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    board=d["board"]
    checked(len(set(board))==LAYOUTS and np.all(np.bincount(board-board.min())==40),"Missing layout pair")
    missing=np.unique(board[~d["keep"]])
    d["keep"]=~np.isin(board,missing)
    checked(d["keep"].any(),"No complete boards")
    arms,info=choices(d)
    if dry:
        with np.load(G12/"choices.npz",allow_pickle=False) as src:
            checked(np.array_equal(src["vision"],arms["vision"]),"Changed G12 choices")
    return d,arms,info,dict(batches=meta,excluded=missing.tolist(),complete=LAYOUTS-len(missing))


def prepare():
    from strategy_v2.g15_report import write
    from strategy_v2.g15_check import verify
    protocol=lock()
    with TemporaryDirectory() as tmp:
        report=write(Path(tmp),True,protocol)
        proof=verify(Path(tmp),True,protocol)
        contrasts=report["comparisons"]
        result=dict(protocol=protocol,source="G12 training archive only. Never interpret as G15 blind performance.",
                  identity=proof,original=contrasts["vision"]["all"]["wins"],
                  changed={k:contrasts[k+"_vs_vision"]["all"]["changed"] for k in ("keep","extra")},
                  drivers={k:v["single_car_checked"] for k,v in report["proof"]["batches"].items()})
        checked(result["original"]==[949,973] and min(result["changed"].values())>=20,"Preflight contrast too weak")
        save(OUT/"preflight.json",result)
        print(result,flush=True)


if __name__=="__main__":
    prepare()
