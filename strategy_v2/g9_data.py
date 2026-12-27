"""CPU audit of G9 raw branches. Keep all opponent/side replicates grouped by layout."""
import numpy as np
from strategy_v2.g6_data import ROOT,read,save,digest,checked
from strategy_v2.g9_design import OUT,SEEDS,DR,RIVALS_,LAYOUTS,N,SHAPE,plan
from strategy_v2.g9_design import FORK,HISTORY,RECORD,END,NAMES,FEATURES
from strategy_v2.g8_inputs import STEPS,vision,decision
from strategy_v2.g9_inputs import features,plate_bits

FT=FORK-RECORD
HORIZONS=(22,24,26,28)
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
    w,v,health,t=d["winner"],d["valid"].astype(bool),d["health"],d["gold_time"]
    checked(v.shape==(5,N) and np.array_equal(v,health==0),"Health")
    touched=d["score"]>0
    board=np.where(touched.sum(2)==1,touched.argmax(2),-1)
    checked(np.array_equal(board[v],w[v]) and np.array_equal((t>0)[v],touched.any(2)[v]),"First score")
    checked(((t>=0)&(t<=60.0001)).all(),"Time range")
    live=d["active"]
    frame=np.arange(RECORD,END+1)*.15
    expected=(t[:,:,None]>frame+.0005)|(t[:,:,None]==0.)
    checked(live.shape==(5,N,T) and np.array_equal(live[v],expected[v]),"Accidental post-event action")
    local=d["local"]
    checked(local.shape==(5,N,T,len(FEATURES)) and not local[~live].any() and np.isfinite(local).all(),"Local telemetry")
    common=[0,1,3,4]
    checked(len(set(d["prefix"][common]))==1,"Shared late fork")
    for key in ("tracks","qpos","contact","pressure","local","active"):
        z=d[key]
        checked((z[:,:,:FT+1]==z[:1,:,:FT+1]).all(),"Early prefix "+key)
        checked((z[common,:,:FT+5]==z[:1,:,:FT+5]).all(),"Late prefix "+key)
    checked(d["pressure"].shape==(5,N,T,2,4,3) and np.isfinite(d["pressure"]).all(),"Pressure")
    checked(d["contact"].shape==(5,N,T,2,32) and d["qpos"].shape==(5,N,T,100),"Physics")
    checked(np.isfinite(d["qpos"]).all() and np.isin(d["colors"],[1,2]).all(),"Pieces")
    st=d["state"]
    checked(st.shape==(5,N,2,6) and (st[:,:,0]==st[:1,:,0]).all() and (st[common]==st[:1]).all(),"Planner")
    cmd=d["cmd"]
    checked(cmd.shape==(5,N,T,2,2) and np.isfinite(cmd).all() and not cmd[~live].any(),"Commands")
    for i,name in enumerate(NAMES):
        j=FT if i==2 else FT+4
        checked((cmd[i,:,:j]==cmd[0,:,:j]).all(),"Changed before fork")
        checked((cmd[i,:,j,1]==cmd[0,:,j,1]).all(),"Opponent command")
        expected=np.zeros((N,T),np.int8)
        if i in (2,3):
            expected[:,j]=live[i,:,j]&(st[i,:,i-2,:3].min(1)<1.e4)
        if i==4:
            depth=local[0,:,j,0]
            on=(depth>420.)&(depth<2300.)
            expected[:,j:j+5]=on[:,None]*live[i,:,j:j+5]*np.asarray([2,2,2,2,-1])
        checked((expected==d["override"][i]).all(),"Override "+name)
        ok=expected[:,j]==0
        checked((cmd[i,ok,j,0]==cmd[0,ok,j,0]).all(),"Baseline command")
    keep=v.reshape(5,*SHAPE).all((0,-1))
    use=np.repeat(keep.reshape(-1),2)
    checked(d["foul_counts"].shape==(5,N,2,3) and (d["foul_counts"]>=0).all(),"Risk")
    return d,use


def commands(vel,side):
    """Dominant commanded axis, velocity in m/s. No direction for commands below 0.1."""
    vx=vel[...,0]*(1.-2.*side[None,:,None])
    vy=vel[...,1]
    xdom=np.abs(vx)>=np.abs(vy)
    return np.where(vx**2+vy**2<.01,0,np.where(xdom,np.where(vx<0,1,2),np.where(vy<0,3,4)))



def camera_frames(d,side):
    # No physics fields are seen by this function.
    x=d["local"][0]
    tr=d["tracks"][0]
    times=np.array([12,16,*STEPS])-RECORD
    return np.stack([vision(x[:,j],tr[:,j],side) for j in times],1)


def physical_labels(d,side):
    """Ground truth from sampled solver contact pairs and exact same-ID motion."""
    n=len(side)
    ix=np.arange(n)
    q=d["qpos"]
    disks=q[:,:,:,4:].reshape(5,n,T,32,3)
    own=d["colors"]==side[:,None]+1
    indices=np.asarray(STEPS)-RECORD
    touches=d["contact"].transpose(0,1,3,2,4)[:,ix,side]
    direction=(1.-2.*side)[None,:,None,None]
    x=disks[...,0]
    delta=1000.*direction*(x[:,:,indices-4]-x[:,:,indices])
    now=touches[:,:,indices]
    prior=touches[:,:,indices-4]
    # At least 60 mm toward our end while touching the same own disc at both samples.
    own_now=now&own[None,:,None,:]
    held=own_now&prior
    carried=held&(delta>=60.)
    labels=np.stack((now.any(-1),own_now.any(-1),held.any(-1),carried.any(-1)),3)
    return labels.transpose(1,0,2,3),np.where(held,delta,-1.e4).max(-1).transpose(1,0,2)



def data_one(tag):
    raw,keep=audit(tag)
    idx=np.arange(N)
    side=idx%2
    frames=camera_frames(raw,side)
    st=raw["state"][0]
    w=raw["winner"]
    risk=(raw["foul_counts"][:,idx,side]>0).any(-1)
    active=raw["active"][:,:,np.array(STEPS)-RECORD]
    labels,dx=physical_labels(raw,side)
    bysource=raw["pressure"][0,idx,:,side]
    commands0=raw["cmd"][0,:,:,0]
    physical=raw["contact"][0,idx,:,side]
    return dict(frames=frames,state=st,keep=keep,active=active.transpose(1,0,2),measured=bysource.sum(-1),
           bysource=bysource,cmd=commands0,labels=labels,dx=dx,physical=physical,
           skills=raw["skills"][:,:,:,1].transpose(1,0,2),rival_cmd=raw["cmd"][:,:,:,1,:].transpose(1,0,2,3),
           risk=risk.T.astype(float),win=(w==side[None,:]).T.astype(float),pending=(w<0).T.astype(float),
           board=raw["board"],domain=np.full(N,int(tag.endswith("_dr"))),opponent=idx//(2*LAYOUTS),side=side)


def build(d,bits,j,with_pads=True):
    t=FT+4*j
    state=d["state"][:,min(j,1)]
    x,mask,fast=features(d["frames"][:,j:j+3],state,d["side"],d["cmd"][:,t-4:t],bits[:,t-3:t+1],with_pads)
    live=d["active"][:,0,j]&d["keep"]
    return x,mask&live[:,None],fast


def load(stage):
    checked(stage in ("train","test"),"Stage")
    ds=[data_one(t) for t in SEEDS if t.startswith(stage)]
    data={k:np.concatenate([d[k] for d in ds]) for k in ds[0]}
    checked(len(set(data["board"]))==2*LAYOUTS,"Board groups")
    return data
