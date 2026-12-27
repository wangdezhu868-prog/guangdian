"""Prospective validation recipe. Run --collect on the GPU only with a scheduled window."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic
import numpy as np
from strategy_v2.g9_next import freeze,request
from strategy_v2.g9_data import read,save,digest,checked,ROOT,OUT,RIVALS_,N,SHAPE,plate_bits,FT,FORK,RECORD,LAYOUTS
from strategy_v2.g8_inputs import vision
from strategy_v2.g9_report import contrast

DEST=OUT/"next"
ARMS=("ppo","repeat","race")


def recipe():
    cfg=freeze()
    for filename,h in {**cfg["hashes"],**read(OUT/"plan.json")["sha256"]}.items():
        checked(h==digest(ROOT.parent/filename),"Changed "+filename)
    jobs=[]
    for i,row in enumerate(cfg["batch"]):
        checked(row["layouts"]==LAYOUTS,"Board count")
        jobs.extend([(f"block_{i:02d}_main",row["standard"]),(f"block_{i:02d}_dr",row["random"])])
    checked(len(jobs)*N==cfg["n_starts"],"Start count")
    files=(Path(__file__),ROOT/"g9_report.py",ROOT/"g8_score.py",ROOT/"g3_report.py",ROOT/"g9_data.py")
    spec=dict(protocol=digest(OUT/"next.json"),hashes={p.name:digest(p) for p in files},
              order=dict(jobs),arms=list(ARMS),dr=cfg["dr_seed"])
    path=OUT/"next_recipe.json"
    save(path,spec)
    return spec,digest(path)


def collect():
    cfg,protocol=recipe()
    import torch
    import warp as wp
    import strategy_v2.g9_gpu as backend
    backend.DR=cfg["dr"]
    info=backend.install()
    checked(torch.cuda.is_available(),"CUDA required")
    DEST.mkdir(exist_ok=True)
    save(DEST/"geometry.json",info)

    class Trial(backend.GoldBranches):
        @torch.no_grad()
        def sample(self,tag,seed):
            self.prepare(seed,tag.endswith("_dr"))
            a=self.arena
            backend.check_model(a.model)
            checked(not a._lidar_mask.numpy().any(),"Wrong tracking")
            checked(a.max_control_steps==400 and a.golden,"Wrong mode")
            checked(int(a.model.opt.cone)==0 and [a.model.geom(k+"_plate").id for k in ("red","white")]==[4,5],"Contact model")
            checked([a.model.geom(f"d{i}").id for i in range(32)]==list(range(6,38)),"Piece order")
            dr=a.dr_params.numpy().reshape(*SHAPE,-1)
            checked((dr==dr[:1,:,:1]).all(),"Domain mismatch")
            self.start_tick=-1
            self.states={}
            for t in range(FORK):
                self.tick(t)
            snap=self.checkpoint()
            self.prior=self.truth()
            self.start_tick=FORK
            rows={}
            for arm in (ARMS[::-1] if tag.endswith("_dr") else ARMS):
                self.restore(FORK,snap)
                h=sha256()
                for dst,_ in snap[0]:
                    h.update(dst.numpy().tobytes())
                for dst,_ in snap[1]:
                    h.update(dst.cpu().numpy().tobytes())
                for t in range(FORK,a.max_control_steps):
                    self.tick(t,arm)
                end=a.finish()
                r=rows[arm]={k:end[k].numpy().copy() for k in ("score","gold_time","winner","health","valid","foul_counts")}
                r["prefix"]=h.hexdigest()
                r["state"]=self.states[FORK].copy()
                for j,key in enumerate(("active","local","cmd","skills","override","qpos","contact","tracks","pressure")):
                    r[key]=np.stack([self.rec[t][j] for t in range(RECORD,FORK+1)],1)
                print(tag,arm,"healthy",int(r["valid"].sum()),flush=True)
            z={k:np.stack([rows[a][k] for a in ARMS]) for k in rows["ppo"]}
            z.update(board=a.seeds.numpy().copy(),dr=dr[0,:,0].copy())
            return z

    runner=None
    for tag,seed in cfg["order"].items():
        path=DEST/(tag+".npz")
        log=path.with_suffix(".json")
        if log.exists():
            checked(read(log)["protocol"]==protocol and read(log)["sha256"]==digest(path),"Archive changed")
            continue
        checked(not path.exists(),"Unconfirmed partial archive")
        stamp=monotonic()
        if runner is None:
            checked(torch.cuda.mem_get_info()[0]>2300*2**20,"Insufficient free GPU memory")
            runner=Trial(N,shared_localization=True)
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            data=runner.sample(tag,seed)
        decode(data,tag,seed)
        np.savez_compressed(path,**data)
        save(log,dict(protocol=protocol,tag=tag,seed=seed,sha256=digest(path),gpu=torch.cuda.get_device_name(),
                 seconds=round(monotonic()-stamp,2)))


def decode(z,tag,seed):
    checked(np.array_equal(z["board"].reshape(SHAPE),np.broadcast_to(seed+np.arange(LAYOUTS)[None,:,None],SHAPE)),"Board layout")
    checked(len(set(z["prefix"]))==1,"Snapshot fingerprint")
    for key in ("active","state","local","qpos","contact","tracks","pressure"):
        a=z[key]
        checked(a.shape[:2]==(3,N) and (a==a[:1]).all() and np.isfinite(a).all(),"Changed at fork "+key)
    cmd=z["cmd"]
    checked(cmd.shape==(3,N,FT+1,2,2) and np.isfinite(cmd).all(),"Command shape")
    checked(z["pressure"].shape==(3,N,FT+1,2,4,3) and (z["pressure"]>=0.).all(),"Face measurements")
    checked(z["dr"].shape[0]==LAYOUTS and np.isfinite(z["dr"]).all(),"Bad DR")
    checked((cmd[:,:,:FT]==cmd[:1,:,:FT]).all() and (cmd[:,:,FT,1]==cmd[:1,:,FT,1]).all(),"Prefix commands")
    checked((cmd[0,:,FT]==cmd[1,:,FT]).all(),"First PPO command")
    expected=z["active"][2,:,FT]&(z["state"][2,:,:3].min(1)<1.e4)
    checked(np.array_equal(z["override"][2,:,FT],expected) and not z["override"][:2].any(),"Action mismatch")
    score=z["score"]>0
    w=z["winner"]
    valid=z["valid"].astype(bool)
    checked(np.array_equal(valid,z["health"]==0),"Health")
    checked(np.array_equal(np.where(score.sum(2)==1,score.argmax(2),-1)[valid],w[valid]),"Winner")
    checked(np.array_equal((z["gold_time"]>0)[valid],score.any(2)[valid]),"Clock")
    end=z["gold_time"][:,:,None]
    expected_active=(end==0.)|(end>np.arange(RECORD,FORK+1)*.15+.0005)
    checked(np.array_equal(z["active"][valid],expected_active[valid]),"Using terminated trajectory")
    keep=np.repeat(valid.reshape(3,*SHAPE).all((0,-1)).ravel(),2)
    ids=np.arange(N)
    side=ids%2
    frames=np.stack([vision(z["local"][0,:,j],z["tracks"][0,:,j],side) for j in (0,4,FT)],1)
    pressed=plate_bits(z["pressure"][0,ids,:,side].sum(-1))[:,FT]
    active=z["active"][0,:,FT]&keep
    ask,raw,_=request(frames,z["state"][0],pressed,active)
    return dict(win=(w.T==side[:,None]).astype(float),risk=(z["foul_counts"][:,ids,side]>0).any(-1).T.astype(float),
           pending=(w.T<0).astype(float),keep=keep,board=z["board"],domain=np.full(N,int(tag.endswith("_dr"))),
           opponent=ids//(2*LAYOUTS),ask=ask,g8=raw&active,pressed=pressed.any(1))


def evaluate():
    cfg,protocol=recipe()
    data=[]
    hashes={}
    for tag,seed in cfg["order"].items():
        path=DEST/(tag+".npz")
        meta=read(path.with_suffix(".json"))
        h=hashes[tag]=digest(path)
        checked(meta["protocol"]==protocol and meta["sha256"]==h and meta["seed"]==seed,"Bad archive")
        with np.load(path,allow_pickle=False) as z:
            data.append(decode(dict(z),tag,seed))
    d={k:np.concatenate([a[k] for a in data]) for k in data[0]}
    checked(len(set(d["board"]))==len(data)*LAYOUTS,"Repeated layouts")
    act=np.where(d["ask"],2,0)
    g8=np.where(d["g8"],2,0)
    p=contrast(d,act)
    q=contrast(d,act,1)
    passes=(p["primary"]["ci_pp"][0]>0 and all(s["gain"]>0 for s in p["domains"].values())
            and p["risky"]["gain"]<=0 and q["primary"]["gain"]>=0)
    out=dict(protocol=protocol,raw=hashes,vs_ppo=p,vs_repeat_requested=q,
             repeat=contrast(d,np.ones_like(act)),vs_g8=contrast(d,act,g8,False),
             vetoes=int((d["ask"]!=d["g8"]).sum()),eligible_for_review=passes)
    save(DEST/"report.json",out)
    print(p["primary"],"simulation only")


if __name__=="__main__":
    parser=ArgumentParser()
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--collect",action="store_true")
    options.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    if args.collect:
        collect()
    elif args.evaluate:
        evaluate()
    else:
        print("Frozen protocol only, no new outcomes",recipe()[1])
