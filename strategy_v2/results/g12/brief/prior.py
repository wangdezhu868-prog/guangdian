"""CPU retrospective prior for a future 4.20 s counter-intercept branch. No control output."""
import sys
import os
import json
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import numpy as np
from strategy_v2.g12_plan import SEEDS,OUT,ROOT,read,save,digest,checked,RECORD


def camera_signals(local,tr,s):
    """Only same-tick camera tracks and motion estimates. Distances are field mm."""
    x=np.asarray(local)
    side=np.asarray(s)
    fresh=(tr[:,:,4]>=0)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.6)
    depth=np.where(side[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    near=[]
    for team,center in ((side,200.),(1-side,2800.)):
        ok=fresh&(tr[:,:,2]==team[:,None])
        dx=np.maximum(np.abs(depth-center)-166.5,0.)
        dy=np.maximum(np.abs(tr[:,:,1]-1000.)-266.5,0.)
        near.append(np.where(ok,np.hypot(dx,dy),np.inf).min(1))
    valid=np.isfinite(near[0])&np.isfinite(near[1])
    warn=valid&(near[1]+100.<near[0])
    # A partial check of skills.py:542, in coordinates oriented toward our own goal at x=200.
    # Stricter camera freshness and hard color. No posterior lanes, ETA or collision checks here.
    seen=x[:,11]>.5
    ex=x[:,0]-x[:,12]
    ey=1000.+x[:,20]+x[:,21]
    pred_x=np.clip(ex+1.5*x[:,14],150.,2850.)
    pred_y=np.clip(ey+1.5*x[:,22],150.,1850.)
    opp=fresh&(tr[:,:,2]==(1-side)[:,None])
    lane=(tr[:,:,1]>=680.)&(tr[:,:,1]<=1320.)
    aligned=np.hypot(depth-pred_x[:,None],tr[:,:,1]-pred_y[:,None])<=480.
    hint=seen&(np.hypot(ex-2800.,ey-1000.)<=1550.)&(opp&lane&aligned).any(1)
    return dict(known=valid,warn=warn,geometry=hint,both=warn&hint)


def summarize(k,flags,row):
    mask=k&row["active"]
    r={}
    win,lost=row["won"],row["lost"]
    for name,v in flags.items():
        subset=mask&v
        counts={}
        for tag,scope in (("all",mask),("red",mask&(row["side"]==0)),("white",mask&(row["side"]==1)),
                     ("standard",mask&(row["domain"]==0)),("random",mask&(row["domain"]==1))):
            z=scope&subset
            ref=row["ppo"]
            counts[tag]=dict(live=scope.sum(),all_losses=(scope&lost).sum(),triggers=z.sum(),
                  boards=len(set(row["board"][z])),win=(z&win).sum(),loss=(z&lost).sum(),
                  rival_by8=(z&lost&(row["time"]<=8)).sum(),
                  ppo_wins_not_this=(z&~win&ref).sum(),candidate_wins_not_ppo=(z&win&~ref).sum(),
                  caught_late=(z&~win&ref&(row["ppo_time"]>8)).sum(),
                  flagged=(z&row["risk"]).sum(),already_skill11=(z&(row["skill"]==11)).sum(),
                  ppo_wins_but_no_alert=(scope&ref&~win&~v).sum())
        r[name]=counts
    return r


def main():
    verified=read(OUT/"verified.json")
    for name,h in verified["data"].items():
        checked(digest(OUT/name)==h,name)
    payload=dict(verified=digest(OUT/"verified.json"),source=digest(Path(__file__)),
            skill=digest(ROOT/"skills.py"),t=28,
            meaning="4.20 s pre-action only. Geometry is a hard-color approximation. No alternative 4.20 s intervention labels.")
    data=[]
    for suffix in SEEDS:
        with np.load(OUT/(suffix+".npz"),allow_pickle=False) as p:
            snapshot={k:p[k][:,:,28-RECORD] for k in ("local","tracks","active","skills")}
            snapshot.update({k:p[k] for k in ("winner","gold_time","foul_counts")})
            data.append(snapshot)
    h={k:np.concatenate([d[k] for d in data],axis=1) for k in data[0]}
    with np.load(OUT/"choices.npz",allow_pickle=False) as f:
        side=f["side"]
        idx=np.arange(len(side))
        for name in ("ppo","vision","vision100","fused","fused100"):
            a=f[name]
            sig=camera_signals(h["local"][a,idx],h["tracks"][a,idx],side)
            row=dict(board=f["board"],side=side,domain=f["domain"],active=h["active"][a,idx],
                won=h["winner"][a,idx]==side,lost=h["winner"][a,idx]==1-side,ppo=h["winner"][0]==side,
                time=h["gold_time"][a,idx],ppo_time=h["gold_time"][0],
                risk=(h["foul_counts"][a,idx,side]>0).any(1),skill=h["skills"][a,idx,0])
            out=payload[name]=dict(all=summarize(f["keep"],sig,row))
            if name!="ppo":
                out["requested"]=summarize(f["keep"]&(a>0),sig,row)
            print(name,[(k,v["all"]["triggers"],v["all"]["loss"],v["all"]["win"],
                              v["all"]["ppo_wins_not_this"]) for k,v in out["all"].items()])
    plain=json.loads(json.dumps(payload,default=lambda obj:obj.item()))
    save(HERE/"prior.json",plain)


if __name__=="__main__":
    main()
