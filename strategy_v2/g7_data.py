"""CPU audit of G7 raw branches. Keep all opponent/side replicates grouped by layout."""
import numpy as np
from strategy_v2.g6_data import ROOT,read,save,digest,checked
from strategy_v2.g7_design import OUT,SEEDS,DR,RIVALS_,LAYOUTS,N,SHAPE,plan
from strategy_v2.g7_options import FORK,HISTORY,RECORD,END,NAMES,FEATURES,allowed,decision_input

FT=FORK-RECORD
HORIZONS=(36,38,40,42)
T=END-RECORD+1


def source_hashes(stage):
    return {s:digest(OUT/s) for s in ["geometry.json","plan.json",*[k+e for k in SEEDS if k.startswith(stage) for e in (".npz",".json")]]}


def audit(tag):
    meta=read(OUT/(tag+".json"))
    path=OUT/(tag+".npz")
    checked(meta["tag"]==tag and meta["seed"]==SEEDS[tag] and meta["protocol"]==plan(),"Wrong branch file")
    checked(meta["digest"]==digest(path),"Raw hash")
    info=read(OUT/"geometry.json")
    checked(info["full_width_mm"]==[294,294] and info["shape"]=="box294","Geometry")
    for file,h in info["sources"].items():
        checked(digest(ROOT.parent/file)==h,"Geometry code "+file)
    with np.load(path,allow_pickle=False) as f:
        d=dict(f)
    checked(d["sizes"].shape==(2,2) and np.allclose(d["sizes"],294.),"Plate width")
    checked(not d["trackers"].any() and d["trackers"].shape==(N,2),"Non-camera")
    checked(d["dr"].shape[0]==LAYOUTS and np.isfinite(d["dr"]).all(),"Bad domain")
    checked(np.array_equal(d["board"].reshape(SHAPE),np.broadcast_to(SEEDS[tag]+np.arange(LAYOUTS)[None,:,None],SHAPE)),"Board IDs")
    checked(len(set(d["prefix"]))==1 and len(d["prefix"][0])==64,"Restored states")
    w,v,health,t=d["winner"],d["valid"].astype(bool),d["health"],d["gold_time"]
    checked(v.shape==(4,N) and np.array_equal(v,health==0),"Health")
    touched=d["score"]>0
    board=np.where(touched.sum(2)==1,touched.argmax(2),-1)
    checked(np.array_equal(board[v],w[v]) and np.array_equal((t>0)[v],touched.any(2)[v]),"First score")
    checked(((t>=0)&(t<=60.0001)).all(),"Time range")
    live=d["active"]
    frame=np.arange(RECORD,END+1)*.15
    expected=(t[:,:,None]>frame+.0005)|(t[:,:,None]==0.)
    checked(live.shape==(4,N,T) and np.array_equal(live[v],expected[v]),"Accidental post-event action")
    local=d["local"]
    checked(local.shape==(4,N,T,len(FEATURES)) and not local[~live].any() and np.isfinite(local).all(),"Local telemetry")
    checked(np.array_equal(local[:,:,:FT+1],np.broadcast_to(local[0,:,:FT+1],local[:,:,:FT+1].shape)),"Fork frame")
    checked(np.array_equal(live[:,:,:FT+1],np.broadcast_to(live[0,:,:FT+1],live[:,:,:FT+1].shape)),"Fork activity")
    cmd=d["cmd"]
    checked(cmd.shape==(4,N,T,2,2) and np.isfinite(cmd).all() and not cmd[~live].any(),"Commands")
    checked(d["skills"].shape==(4,N,T,2) and (d["skills"][~live]==-1).all(),"Skills")
    elig=allowed(local[0,:,FT])&live[0,:,FT]
    for i,(name,steps) in enumerate(zip(NAMES,(0,0,2,8))):
        q=cmd[i,:,:FT+1]
        original=cmd[0,:,:FT+1]
        unchanged=np.ones(q.shape[:3],bool)
        if steps:
            unchanged[elig,FT,0]=False
        checked(np.array_equal(q[unchanged],original[unchanged]),"Changed initial command "+name)
        elapsed=np.arange(T)-FT
        spec=(np.where((elapsed>=0)&(elapsed<steps),1,np.where(elapsed==steps,-1,0))
              if steps else np.zeros(T,int))
        checked(np.array_equal(d["override"][i],spec[None,:]*elig[:,None]*live[i]),"Option trace "+name)
    keep=v.reshape(4,*SHAPE).all((0,-1))
    use=np.repeat(keep.reshape(-1),2)
    checked(d["foul_counts"].shape==(4,N,2,3) and (d["foul_counts"]>=0).all(),"Risk")
    return d,elig,use


def commands(vel,side):
    """Dominant commanded axis, velocity in m/s. No direction for commands below 0.1."""
    vx=vel[...,0]*(1.-2.*side[None,:,None])
    vy=vel[...,1]
    xdom=np.abs(vx)>=np.abs(vy)
    return np.where(vx**2+vy**2<.01,0,np.where(xdom,np.where(vx<0,1,2),np.where(vy<0,3,4)))


def data_one(tag):
    raw,eligible,keep=audit(tag)
    side=np.arange(N)%2
    rows=np.arange(N)
    w=raw["winner"]
    win=w==side[None]
    risk=(raw["foul_counts"][:,rows,side]>0).any(-1)
    ht=np.asarray(HORIZONS)-RECORD
    frames=raw["local"][0][:,np.asarray(HISTORY)-RECORD]
    labels=commands(raw["cmd"][:,:,ht,1,:],side)
    future=raw["active"][:,:,ht]
    labels=np.where(future,labels,np.where(win[:,:,None],5,np.where(w[:,:,None]<0,7,6)))
    response=np.where((labels[:1]<5)&(labels[1:]<5),(labels[:1]!=labels[1:]).astype(int),2)
    return dict(frames=frames,x=decision_input(frames),eligible=eligible,keep=keep,board=raw["board"],
        domain=np.full(N,int(tag.endswith("_dr"))),opponent=rows//(2*LAYOUTS),side=side,
        active=raw["active"][0,:,FT],win=win.T.astype(float),risk=risk.T.astype(float),
        pending=(w<0).T.astype(float),timing=raw["gold_time"].T,
        cmd=labels.transpose(1,0,2),response=response.transpose(1,0,2),
        skill=raw["skills"][:,:,ht,1].transpose(1,0,2),
        changed=(raw["cmd"][:,:,FT,0]!=raw["cmd"][0,:,FT,0]).any(-1).T)


def load(stage):
    checked(stage in ("train","test"),"Stage")
    ds=[data_one(t) for t in SEEDS if t.startswith(stage)]
    data={k:np.concatenate([d[k] for d in ds]) for k in ds[0]}
    checked(len(set(data["board"]))==2*LAYOUTS,"Board groups")
    return data
