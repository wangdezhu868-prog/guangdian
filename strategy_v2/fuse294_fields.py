"""Numerical fields for action-conditioned RTDL. No telemetry, world IDs, team, teacher targets or RNG.
Inputs to the sequence summary end at 102s. A 111s query may see only its actual 105s branch.
"""
import numpy as np
from strategy_v2.stable294_data import IN,MODEL,ROOT,OUT as PRIOR,history,labels,digest,read,save
from strategy_v2.stable294_policy import Ensemble,arguments,goodness,decide
from strategy_v2.stable294_far import Estimate
from strategy_v2.stable294_routes import Routes,bounded
from strategy_v2.reserve_backward import select,restore,infer,design
from strategy_v2.pulse_data import join
OUT=ROOT/"results/fuse294"
FOLDER=OUT/"model"
NAMES=("local","fused")
TARGETS=("gain","alarm","shift","gate")
SCALE=np.array([3.,1.],np.float32)

def at_gate(xy):
    return (xy[...,0]>2.18)&(np.abs(xy[...,1])<=.38)

def trajectories(tape,routes):
    # Re-use the most recent point at 96 s to predict 102 s; no forecasts extrapolated across a gap.
    if tape.shape[1:]!=(171,58) or tape.dtype!=np.float32 or not np.isfinite(tape).all():
        raise ValueError("expect complete tape through t=102")
    def one(x):
        p,delta,zone,_=routes.batch(x[:,:161])
        current=x[:,:161,2:4]*SCALE
        valid=x[:,:161,6]>.5
        parts=[]
        for h,delay in enumerate((2,5,10)):
            endpoint=x[:,delay:delay+161,2:4]*SCALE
            ok=valid&(x[:,delay:delay+161,6]>.5)
            expect=bounded(current+delta[:,:,h])
            err=endpoint-expect
            dist=np.linalg.norm(err,axis=2)
            for first in (0,136):
                mask=ok.copy()
                mask[:,:first]=False
                den=mask.sum(1).clip(1)
                avg=lambda u:(u*mask).sum(1)/den
                parts.extend([mask[:,first:].mean(1),avg(dist),avg(err[...,0]),avg(err[...,1]),
                              avg(at_gate(endpoint)),avg(zone[:,:,h,0]),avg(zone[:,:,h,1])])
            parts.extend([ok[:,-1],err[:,-1]*ok[:,-1,None],zone[:,-1,h]*valid[:,-1,None]])
        parts.extend([p[:,-1].max(1)*valid[:,-1],at_gate(current[:,-1])&valid[:,-1]])
        return np.column_stack(parts).astype("f")
    return np.vstack([one(tape[a]) for a in np.array_split(np.arange(len(tape)),1+len(tape)//96)])

def gate_fields(arg,late,model):
    n=len(arg["x"])
    p=np.vstack([model.run({k:arg[k][ix] for k in IN},late) for ix in
                 np.array_split(np.arange(n),1+n//160)])
    val=np.arange(65)
    ours=arg["x"][:,-1,10]*20
    mean=p@val
    return np.column_stack([p[:,0],p[:,4:].sum(1),p[:,8:].sum(1),mean/10.,
          np.sqrt((p@(val**2)-mean**2).clip(0))/10.,(p*(val[None]>ours[:,None])).sum(1),
          (ours-mean)/10.,p.max(1)]).astype("f")

def predicted(z):
    return {k:v.mean(1) for k,v in z.items()}

def echo(z):
    # What each possible current move is expected to elicit vs maintaining the current skill.
    n=len(z["intent"])
    pair=z["response"].reshape(n,2,3,5,5)
    other=pair.sum(-2)
    induced=other[...,1]-pair[:,:,:,1,1]
    leave=pair[:,:,:,1].sum(-1)-pair[:,:,:,1,1]
    def prepend(x):
        return np.concatenate((np.zeros_like(x[:,:1]),x),1)
    return np.concatenate([np.concatenate([z["natural"][:,None],other],1).reshape(n,3,15),
        prepend(z["prob_turn"]),prepend(induced),prepend(leave)],2)

def encoder(arg,z,late,tree,ok,previous=None):
    arguments(arg,late)
    n=len(ok)
    mid=predicted(z)
    x,p,h=arg["x"],arg["p"],arg["h"]
    here=x[:,-1]
    if not np.array_equal(here[:,6]>.5,ok):raise ValueError("freshness")
    now=here[:,2:4]*SCALE
    flag=(p[:,:,13]>.5)
    own=(p[:,:,4]>.5)&(p[:,:,11]>.5)&flag
    foe=(p[:,:,4]<-.5)&(p[:,:,12]>.5)&flag
    if late:
        past=previous
        if past.shape!=(n,3,24):raise ValueError("need previous forecast")
        prev=past[np.arange(n),h[:,13:16].argmax(1)]
    else:prev=np.zeros((n,24),np.float32)
    q=goodness(z,late)[0]["free_net"]
    rm=mid["reward"]
    avg=rm[...,4]-rm[...,0]+.5*(rm[...,3]-rm[...,1])
    local=np.column_stack([here[:,:15],here[:,18:19],here[:,58:62],h,
        (p[:,:,5]*own).sum(1),(p[:,:,5]*foe).sum(1),flag.sum(1)/32.,
        mid["intent"],mid["prior"],now-mid["prior"],mid["natural"].reshape(n,-1),prev,tree])
    action=echo(mid)
    def col(t):
        return t.reshape(n,3,3,-1)
    pi=np.eye(3,dtype="f")
    a=np.broadcast_to(pi[None,:,None],(n,3,3,3))
    b=np.broadcast_to(pi[None,None,:],(n,3,3,3))*(0. if late else 1.)
    branch=np.concatenate([a,b,np.broadcast_to(action[:,:,None],(n,3,3,24)),
        col(rm),col(mid["warning"]),col(mid["movement"]),col(mid["loss_if_turned"]),
        col(mid["wdl"]),col(q.mean(1)),col(q.std(1)),col(avg),col(avg-avg[:,:1,:1]),
        col(z["warning"].std(1))],3)
    if late:branch=np.broadcast_to(branch.mean(2,keepdims=True),branch.shape)
    return dict(local=local.astype("f"),arm=branch.astype("f"),base=np.concatenate([rm,mid["warning"][...,None]],3).astype("f")),action

class Frozen:
    def __init__(self):
        self.routes=Routes()
        self.far=Estimate()
        self.net=Ensemble()
        self.trees=[restore("greedy"),restore("late")]
    def stage(self,arg,ready,late,route,previous):
        z=self.net.batch(arg,late)
        tree=infer(design(arg),self.trees[int(late)])
        incumbent=select(tree,ready)
        fields,expect=encoder(arg,z,late,tree,ready,previous)
        fields["extra"]=np.column_stack([route,gate_fields(arg,late,self.far)]).astype("f")
        return fields,expect,incumbent,z

def targets(d,late):
    y,valid=labels(d,late)
    n=len(d["side"])
    i=np.arange(n)
    q=d["mm"][:,:9].reshape(n*3,3,15,68) if late else d["mid_mm"]
    s=np.repeat(d["side"],3 if late else 1)[:,None,None]
    pts=q[:,:,[1,4,9],:4].astype("f")
    v=np.stack([np.where(s==0,pts[...,2],3000-pts[...,0]),np.where(s==0,pts[...,3],pts[...,1])-1000],-1)*.001
    inside=at_gate(v).astype("int64")
    gate=inside[:,:1]*2+inside
    pairs=y["pairs"]
    changed=pairs%5!=pairs//5
    shift=np.concatenate([np.zeros_like(changed[:,:1]),changed],1).astype("f")
    return dict(gain=y["gain"],alarm=y["alarm"].astype("f"),shift=shift,gate=gate),valid

def generate():
    FOLDER.mkdir(exist_ok=True)
    path=FOLDER/"fit.npz"
    if path.exists():raise FileExistsError(path)
    earlier=set(read(MODEL/"fit.json")["boards"])
    frozen=Frozen()
    packed=[];source={}
    for tag in ("fixed","noise"):
        f=PRIOR/tag
        m=read(f/"manifest.json")
        assert digest(f/"data.npz")==m["sha"]
        source[tag]=digest(f/"manifest.json")
        with np.load(f/"data.npz",allow_pickle=False) as src:d=dict(src)
        assert not set(d["board"])&earlier
        route=trajectories(d["tape"],frozen.routes)
        previous=None
        for late in (False,True):
            ids=np.repeat(np.arange(len(route)),3 if late else 1)
            arg,ready=history(d,late)
            fields,expect,inc,z=frozen.stage(arg,ready,late,route[ids],None if not late else previous[ids])
            if not late:previous=expect
            labels_in,valid=targets(d,late)
            keep=valid&ready
            # Stale 105 branches are identical. Keep just the actually executable parent for 111.
            if late:keep&=(np.tile(np.arange(3),len(route))==d["mid_act"].reshape(-1))
            items=dict(**fields,**labels_in,board=d["board"][ids],late=np.full(len(ids),late),inc=inc)
            packed.append({k:v[keep] for k,v in items.items()})
            print(tag,late,int(keep.sum()),flush=True)
        del d
    rows=join(packed)
    assert all(np.isfinite(a).all() for a in rows.values())
    assert np.all(rows["gain"][:,0,0]==2)
    np.savez_compressed(path,**rows)
    meta=dict(n=len(rows["board"]),boards=np.unique(rows["board"]).tolist(),
        code=digest(ROOT/"fuse294_fields.py"),source=source,sha=digest(path),
        shapes={k:list(v.shape) for k,v in rows.items()})
    save(FOLDER/"fit.json",meta)
    print(meta["shapes"])
if __name__=="__main__":generate()
