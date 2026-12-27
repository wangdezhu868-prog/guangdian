"""Audit the actual G12 archived branch data, disjoint from old layouts."""
import numpy as np
from strategy_v2.g12_plan import BASE,EXTRA, OUT,ROOT,N,SHAPE,LAYOUTS,FT,RECORD,END,ARMS,SEEDS,design,digest,read,checked
from strategy_v2.g7_options import FEATURES
from strategy_v2.g11_data import assemble
from strategy_v2.results.g11_audit.mirror import flipped_reset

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
    score_audit(d)
    before(d,tag)
    return d,use



def score_audit(z):
    v=z["valid"].astype(bool)
    q=z["settled_q"]
    checked(q.shape==(4,N,100) and np.isfinite(q).all(),"Final event pose")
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
        checked(a.shape==(4,N,len(steps),*cols) and np.isfinite(a).all(),"Late "+name)
        checked((a[~live]==(-1 if name=="later_skill" else 0)).all(),"Post-goal "+name)


def before(d,tag):
    domain,transform=tag.split("_")
    checked((d["domain"]==int(domain=="random")).all() and
       (d["orientation"]==int(transform=="B")).all(),"Swapped domain")
    checked(np.array_equal(d["side"],np.arange(N)%2),"Swapped color")
    checked(np.array_equal(d["opponent"],np.arange(N)//(2*LAYOUTS)),"Opponent order")
    for key in ("q0","params","delay","colors","values"):
        y=d[key].reshape(*SHAPE,-1)
        checked((y==y[:1,:,:1]).all(),"Same-layout disagreement "+key)
    q=d["q0"]
    checked(q.shape==(N,100) and np.allclose(q[:,:4],[.2,1.8,2.8,.2],atol=2.e-6,rtol=0.),"Starting positions")
    checked(np.isfinite(q).all() and not q[:,6::3].any(),"Bad angle")
    xy=q[:,:][::2][:LAYOUTS,4:].reshape(LAYOUTS,32,3)[:,:,:2]
    checked((np.abs(xy-[1.5,1.])<=.266501).all(),"Initial piece outside center")
    sep=np.linalg.norm(xy[:,:,None,:]-xy[:,None,:,:],axis=-1)+np.eye(32)
    checked(sep.min()>.066998,"Overlapping pieces")
    for c in (1,2):
        mine=d["colors"]==c
        checked((mine.sum(1)==16).all(),"Piece count")
        val=d["values"][mine].reshape(N,16)
        checked((np.sort(val,1)==[1]*5+[2]*4+[3]*4+[5]*2+[10]).all(),"Invalid piece values")
    checked(np.array_equal(d["params"][::2][:LAYOUTS],d["dr"]),"DR metadata")
    checked(np.isin(d["delay"],[0,1]).all(),"Delay")
    if domain=="random":
        checked((d["params"]>=[.24-1e-6,.55-1e-6,.75,.80-1e-6,.05-1e-6,1.]).all() and
                 (d["params"]<=[.400001,.720001,1.,1.150001,.180001,2.]).all(),"DR outside specified bounds")
        checked(len(np.unique(d["dr"],axis=0))==LAYOUTS,"DR repeated")
    else:
        checked(np.allclose(d["params"],[.32,.65,1.,1.,.09,1.]) and not d["delay"].any(),"Unexpected DR")


def transforms(snapshot):
    for domain in ("main","random"):
        a=snapshot[domain+"_A"]
        b=snapshot[domain+"_B"]
        q,c,v=flipped_reset(a["q0"],a["colors"],a["values"])
        for k,ref in (("q0",q),("colors",c),("values",v),("params",a["params"]),("delay",a["delay"])):
            checked(np.array_equal(b[k],ref),"Mismatched mirror "+k)
        qr,cr,vr=flipped_reset(q,c,v)
        checked(np.allclose(qr,a["q0"],rtol=0.,atol=2.e-6) and np.array_equal(cr,a["colors"]) and
             np.array_equal(vr,a["values"]),"Mirror not invertible")
    for t in ("A","B"):
        for k in ("q0","colors","values"):
            checked(np.array_equal(snapshot["main_"+t][k],snapshot["random_"+t][k]),"Base changed with DR")


def evaluation():
    rows=[]
    proof={}
    snapshot={}
    for tag in SEEDS:
        z,keep=audit(tag)
        snapshot[tag]={k:z[k] for k in ("q0","colors","values","params","delay")}
        d=assemble(z,keep,tag.startswith("random"))
        d.update(orientation=z["orientation"],delay=z["delay"],time=z["gold_time"].T.copy())
        rows.append(d)
        log=read(OUT/(tag+".json"))
        proof[tag]=dict(manifest=digest(OUT/(tag+".json")),gpu=log["device"],valid_by_arm=z["valid"].sum(1).tolist(),
             n=int(keep.sum()),wall_time_s=log["seconds"],delayed=int(z["delay"][:2*LAYOUTS:2].sum()))
    transforms(snapshot)
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    b=d["board"]
    checked(len(np.unique(b))==LAYOUTS and np.all(np.bincount(b-BASE)==40),"Incomplete seed blocks")
    invalid=b[~d["keep"]]
    d["keep"]=~np.isin(b,invalid)
    proof["kept_layouts"]=len(set(b[d["keep"]]))
    proof["invalid_layouts"]=np.unique(invalid).tolist()
    checked(proof["kept_layouts"]>0,"No complete seeds")
    return d,proof


if __name__=="__main__":
    print(evaluation()[1])
