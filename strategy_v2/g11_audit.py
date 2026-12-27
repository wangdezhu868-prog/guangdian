"""Audit the actual G11 archived branch data, disjoint from old layouts."""
import numpy as np
from strategy_v2.g11_design import OUT,ROOT,N,SHAPE,LAYOUTS,FT,RECORD,END,ARMS,SEEDS,design,digest,read,checked
from strategy_v2.g7_options import FEATURES
from strategy_v2.g11_data import assemble,join

T=END-RECORD+1


def audit(tag):
    meta=read(OUT/(tag+".json"))
    path=OUT/(tag+".npz")
    checked(meta["tag"]==tag and meta["seed"]==SEEDS[tag] and meta["protocol"]==design(),"Wrong branch file")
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
    common=[0,1,3]
    checked(len(set(d["prefix"][common]))==1,"Shared late fork")
    for key in ("tracks","qpos","contact","pressure","local","active"):
        z=d[key]
        checked((z[:,:,:FT+1]==z[:1,:,:FT+1]).all(),"Early prefix "+key)
        checked((z[common,:,:FT+5]==z[:1,:,:FT+5]).all(),"Late prefix "+key)
    checked(d["pressure"].shape==(4,N,T,2,4,3) and np.isfinite(d["pressure"]).all(),"Pressure")
    checked(d["contact"].shape==(4,N,T,2,32) and d["qpos"].shape==(4,N,T,100),"Physics")
    checked(np.isfinite(d["qpos"]).all() and np.isin(d["colors"],[1,2]).all(),"Pieces")
    st=d["state"]
    checked(st.shape==(4,N,2,6) and (st[:,:,0]==st[:1,:,0]).all() and (st[common]==st[:1]).all(),"Planner")
    cmd=d["cmd"]
    checked(cmd.shape==(4,N,T,2,2) and np.isfinite(cmd).all() and not cmd[~live].any(),"Commands")
    for i,name in enumerate(ARMS):
        j=FT if i==2 else FT+4
        checked((cmd[i,:,:j]==cmd[0,:,:j]).all(),"Changed before fork")
        checked((cmd[i,:,j,1]==cmd[0,:,j,1]).all(),"Opponent command")
        expected=np.zeros((N,T),np.int8)
        if i in (2,3):
            expected[:,j]=live[i,:,j]&(st[i,:,i-2,:3].min(1)<1.e4)
        checked((expected==d["override"][i]).all(),"Override "+name)
        ok=expected[:,j]==0
        checked((cmd[i,ok,j,0]==cmd[0,ok,j,0]).all(),"Baseline command")
    keep=v.reshape(4,*SHAPE).all((0,-1))
    use=np.repeat(keep.reshape(-1),2)
    checked(d["foul_counts"].shape==(4,N,2,3) and (d["foul_counts"]>=0).all(),"Risk")
    return d,use



def evaluation():
    rows=[]
    proof={}
    for tag in SEEDS:
        z,keep=audit(tag)
        d=assemble(z,keep,tag=="random")
        rows.append(d)
        proof[tag]=dict(manifest=digest(OUT/(tag+".json")),valid_by_arm=z["valid"].sum(1).tolist(),
            n=int(keep.sum()),wall_time_s=read(OUT/(tag+".json"))["seconds"],
            changed_first_commands=[int((np.linalg.norm(z["cmd"][i,:,j,0]-z["cmd"][0,:,j,0],axis=1)>.05).sum())
                    for i,j in ((1,FT+4),(2,FT),(3,FT+4))])
    combined=join(rows)
    checked(set(read(OUT/"fit.json")["boards"]).isdisjoint(combined["board"]),"Evaluation prefix used in training")
    return combined,proof
