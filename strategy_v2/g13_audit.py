"""G13 raw identity, legal-action and mirrored score audit, CPU only."""
import numpy as np
from strategy_v2.g13_plan import (ROOT,N,SHAPE,LAYOUTS,FT,RECORD,END,ARMS,SEEDS,design,digest,read,
                                 checked,EXTRA,SKILL,SIGNALS,FORK,folder)
from strategy_v2.g7_options import FEATURES
from strategy_v2.g12_audit import before,transforms
from strategy_v2.g13_policy import gate,VisionPrefix
T=END-RECORD+1
M=len(ARMS)


def audit(base,tag):
    out=folder(base)
    meta=read(out/(tag+".json"))
    path=out/(tag+".npz")
    checked(meta["base"]==base and meta["tag"]==tag and meta["seed"]==SEEDS[tag] and
            meta["protocol"]==design(),"Wrong branch file")
    checked(meta["digest"]==digest(path),"Raw hash")
    info=read(out/"geometry.json")
    checked(info["full_width_mm"]==[294,294] and info["shape"]=="box294","Geometry")
    for file,h in info["sources"].items():
        checked(digest(ROOT.parent/file)==h,"Geometry code "+file)
    with np.load(path,allow_pickle=False) as f:
        d=dict(f)
    return d,verify_batch(d,base,tag)


def prefix_checks(d,base):
    expected=np.zeros((M,N,T),np.int8)
    prior=np.zeros(N,bool)
    st=d["state"]
    checked(st.shape==(N,2,6) and np.isfinite(st).all(),"Prefix route data")
    if base=="vision":
        network=VisionPrefix()
        for j,t in enumerate((20,24)):
            k=t-RECORD
            x=d["local"][0,:,k-5:k+1]
            tr=d["tracks"][0,:,k-5:k+1]
            cmd=d["cmd"][0,:,k-5:k,0]
            active=d["active"][0,:,k]
            on,skills,_=network.advise(t,x,tr,cmd,d["side"],st[:,j],active,prior)
            checked(not (on&prior).any(),"Repeated prefix intervention")
            prior|=on
            expected[:,on,k]=1
            checked(np.all(d["skills"][0,on,k,0]==skills[on]),"Uncommitted prefix")
    return expected


def verify_batch(d,base,tag,*,fixture_seed=None):
    checked(str(d["base"])==base,"Changed base")
    checked(d["sizes"].shape==(2,2) and np.allclose(d["sizes"],294.),"Plate width")
    checked(not d["trackers"].any() and d["trackers"].shape==(N,2),"Non-camera")
    checked(d["dr"].shape[0]==LAYOUTS and np.isfinite(d["dr"]).all(),"Bad domain")
    first=SEEDS[tag] if fixture_seed is None else fixture_seed
    ids=np.broadcast_to(first+np.arange(LAYOUTS)[None,:,None],SHAPE)
    checked(np.array_equal(d["board"].reshape(SHAPE),ids),"Board IDs")
    w,v,health,t=d["winner"],d["valid"].astype(bool),d["health"],d["gold_time"]
    checked(v.shape==(M,N) and np.array_equal(v,health==0),"Health")
    touched=d["score"]>0
    board=np.where(touched.sum(2)==1,touched.argmax(2),-1)
    checked(np.array_equal(board[v],w[v]) and np.array_equal((t>0)[v],touched.any(2)[v]),"First score")
    checked(((t>=0)&(t<=60.0001)).all(),"Time range")
    live=d["active"]
    frame=np.arange(RECORD,END+1)*.15
    expected=(t[:,:,None]>frame+.0005)|(t[:,:,None]==0.)
    checked(live.shape==(M,N,T) and np.array_equal(live[v],expected[v]),"Accidental post-event action")
    local=d["local"]
    checked(local.shape==(M,N,T,len(FEATURES)) and not local[~live].any() and np.isfinite(local).all(),"Local telemetry")
    checked(len(set(d["prefix"]))==1,"Shared t28 prefix")
    for key in ("tracks","qpos","contact","pressure","local","active"):
        q=d[key]
        checked(np.array_equal(q[:,:,:FT+1],np.broadcast_to(q[:1,:,:FT+1],q[:,:,:FT+1].shape)),"Prefix "+key)
    checked(d["pressure"].shape==(M,N,T,2,4,3) and np.isfinite(d["pressure"]).all(),"Pressure")
    checked(d["contact"].shape==(M,N,T,2,32) and d["qpos"].shape==(M,N,T,100),"Physics")
    checked(np.isfinite(d["qpos"]).all() and np.isin(d["colors"],[1,2]).all(),"Pieces")
    cmd=d["cmd"]
    checked(cmd.shape==(M,N,T,2,2) and np.isfinite(cmd).all() and not cmd[~live].any(),"Commands")
    for k in ("cmd","skills"):
        checked((d[k][:,:,:FT]==d[k][:1,:,:FT]).all(),"Changed before t28")
        checked((d[k][:,:,FT,1]==d[k][:1,:,FT,1]).all(),"Opponent t28")
    for k,size in (("aff11",6),("route11",12),("proposal",5),("signals",len(SIGNALS))):
        block=d[k]
        checked(block.shape==(M,N,size) and np.isfinite(block).all(),"Bad fork record "+k)
        checked((block==block[:1]).all(),"Input drift "+k)
    prop=d["proposal"][0]
    checked(np.array_equal(prop[:,0],prop[:,1]) and np.array_equal(prop[:,0],d["aff11"][0,:,0]),"Illegal skill")
    checked((prop[live[0,:,FT],2]==d["skills"][0,live[0,:,FT],FT-1,0]).all(),"Prior skill")
    active=live[0,:,FT]
    flags=gate(FORK,local[0,:,FT],d["tracks"][0,:,FT],d["side"],active,prop)
    checked(np.array_equal(flags,d["signals"][0]),"Pre-action decision mismatch")
    on=flags[:,-1]
    expected=prefix_checks(d,base)
    expected[2,on,FT]=2
    checked(np.array_equal(expected,d["override"]),"Extra or missing intervention")
    checked((d["skills"][2,on,FT,0]==SKILL).all(),"Intervention not executed")
    checked((d["skills"][0,on,FT,0]!=SKILL).all(),"No new intervention")
    for r in (1,2):
        same=np.ones(N,bool) if r==1 else ~on
        for key in ("cmd","skills"):
            checked(np.array_equal(d[key][0,same,FT],d[key][r,same,FT]),"First-step divergence "+key)
    checked(d["foul_counts"].shape==(M,N,2,3) and (d["foul_counts"]>=0).all(),"Risk")
    score_audit(d)
    before(d,tag)
    keep=v.reshape(M,*SHAPE).all((0,1,3))
    return np.tile(np.repeat(keep,2),SHAPE[0])


def score_audit(z):
    v=z["valid"].astype(bool)
    q=z["settled_q"]
    checked(q.shape==(len(ARMS),N,100) and np.isfinite(q).all(),"Final event pose")
    x=q[:,:,4::3]
    y=q[:,:,5::3]
    ok=(y>.7335)&(y<1.2665)
    c=z["colors"][None]
    pts=z["values"][None]
    red=ok&(c==1)&(x>.0335)&(x<.3665)
    white=ok&(c==2)&(x>2.6335)&(x<2.9665)
    team=np.stack([(k*pts).sum(2) for k in (red,white)],2)
    mask=red.any(2).astype(int)+2*white.any(2)
    checked(np.array_equal(team[v],z["score"][v]),"Score orientation or piece value")
    checked(np.array_equal(mask[v],z["gold_mask"][v]),"First score mask")
    # Also verify the sampled prefixes did not already contain a scored piece.
    for poses,live in (("qpos","active"),("later_q","later_live")):
        q=z[poses]
        x,y=q[...,4::3],q[...,5::3]
        hit=(y>.7335)&(y<1.2665)&(((c[:,:,None]==1)&(x>.0335)&(x<.3665))|
                                ((c[:,:,None]==2)&(x>2.6335)&(x<2.9665)))
        checked(not (hit.any(-1)&z[live]&v[:,:,None]).any(),"Already scored in live observation")
    steps=np.asarray(EXTRA)
    t=z["gold_time"][:,:,None]
    live=z["later_live"]
    expected=(t>steps*.15+.0005)|(t==0.)
    checked(np.array_equal(live[v],expected[v]),"Extra sample stopped at wrong time")
    for name,cols in (("later_q",(100,)),("later_cmd",(2,2)),("later_skill",(2,))):
        a=z[name]
        checked(a.shape==(len(ARMS),N,len(steps),*cols) and np.isfinite(a).all(),"Late "+name)
        checked((a[~live]==(-1 if name=="later_skill" else 0)).all(),"Post-goal "+name)



def summary_row(z,keep):
    s=z["side"]
    i=np.arange(N)
    w=z["winner"].T
    change=np.linalg.norm(z["cmd"][2,:,FT,0]-z["cmd"][0,:,FT,0],axis=1)>.05
    return dict(side=s,board=z["board"],domain=z["domain"],orientation=z["orientation"],keep=keep,
            opponent=z["opponent"],delay=z["delay"],time=z["gold_time"].T,pending=(w<0).astype(float),
            risk=(z["foul_counts"][:,i,s]>0).any(2).T.astype(float),win=(w==s[:,None]).astype(float),
            signals=z["signals"][0],proposal=z["proposal"][0],aff=z["aff11"][0],movement=change,
            active=z["active"][0,:,FT],prefix_changed=(z["override"][0]==1).any(1))


def evaluation(base):
    out=folder(base)
    rows=[]
    proof={}
    snapshot={}
    for tag in SEEDS:
        z,keep=audit(base,tag)
        snapshot[tag]={k:z[k] for k in ("q0","colors","values","params","delay")}
        rows.append(summary_row(z,keep))
        log=read(out/(tag+".json"))
        proof[tag]=dict(manifest=digest(out/(tag+".json")),gpu=log["device"],valid_by_arm=z["valid"].sum(1).tolist(),
                        n=int(keep.sum()),wall_time_s=log["seconds"])
    transforms(snapshot)
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    b=d["board"]
    checked(len(np.unique(b))==LAYOUTS and np.all(np.bincount(b-min(b))==40),"Incomplete seed blocks")
    invalid=b[~d["keep"]]
    d["keep"]=~np.isin(b,invalid)
    proof["kept_layouts"]=len(set(b[d["keep"]]))
    proof["invalid_layouts"]=np.unique(invalid).tolist()
    checked(proof["kept_layouts"]>0,"No complete seeds")
    return d,proof
