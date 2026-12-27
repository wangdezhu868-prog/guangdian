"""Portable independent re-count of rematch294. Only NumPy and Python stdlib.

python -I -B rematch294_recheck.py [--root DIR] [--sha256 EVIDENCE_SHA256]

No imports from the simulation, its scoring code, training data or policy.
Evidence preserves full per-start conditions and aggregate replay records.
It is not a fresh verification of every physics state or neural inference.
"""
import argparse
from pathlib import Path
import json
from hashlib import sha256

import numpy as np

SEAL = "60184938e756128f3a03628df2546b326e0cd888305083c52c56371980862fcd"
DOMAINS = (("fixed",61010000),("noise",61020000))
NAMES = ("whole","cart36","blind36")
HERE = Path(__file__).resolve().parent
DEFAULT = HERE if (HERE/"evidence.npz").exists() else HERE/"results/rematch294"


def ensure(value,msg):
    if not value:
        raise ValueError(msg)


def same(a,b,label):
    if isinstance(a,dict):
        ensure(isinstance(b,dict) and set(a)==set(b),label+" keys")
        for k in a:
            same(a[k],b[k],label+"."+str(k))
    elif isinstance(a,list):
        ensure(isinstance(b,list) and len(a)==len(b),label+" length")
        for j,x in enumerate(a):
            same(x,b[j],label+f"[{j}]")
    elif isinstance(a,float):
        ensure(abs(a-b)<=1.e-12,label+" numeric difference")
    else:
        ensure(a==b,label+" mismatch")


def validate(a,seed,meta):
    n,m = 576,384
    row = np.arange(n)
    side = row%2
    rep = row//2%24%3
    boards = seed+row//2%24
    checks = dict(board=boards,role=row//48,side=side,repeat=rep,
                  gold_board=boards[:m,None]+np.array([[800000,1600000]]))
    for k,b in checks.items():
        ensure(np.array_equal(a[k],b),"unexpected "+k)
    for k,shape in {"score":(n,4,2),"regular":(n,4),"risk":(n,4,3),"fouls":(n,4,2,3),
        "raw_match":(n,),"valid":(n,4),"health":(n,4),"action":(n,4,6),"order":(n,4),
        "actual":(n,4),"peaks":(4,3),"gold_peaks":(2,3),"gold_health":(m,2),
        "gold_valid":(m,2),"gold_winner":(m,2),"gold_fouls":(m,2,2,3),
        "cart":(n,),"gate":(n,),"proposed":(n,4,3,3),"cart_fresh":(n,),
        "overflow":(n,4),"gold_overflow":(m,2)}.items():
        ensure(a[k].shape==shape and a[k].dtype.kind in "biu","bad field "+k)
    ensure(np.array_equal(a["valid"],a["health"]==0),"regular validity")
    ensure(np.array_equal(a["gold_valid"],a["gold_health"]==0),"gold validity")
    for k,total in (("peaks",n),("gold_peaks",m)):
        z = a[k]
        ensure(((z[:,0]<total*192)&(z[:,1]<768)&((z[:,2]&~1536)==0)).all(),"capacity "+k)
    for prefix,passes in (("",4),("gold_",2)):
        ov = a[prefix+"overflow"].astype(np.int64)
        flags = a[prefix+"health"].astype(np.int64)
        ensure(((flags&8!=0)==(ov&~1536!=0)).all(),"overflow/health")
        for j in range(passes):
            slot = ov[:,j] if prefix else ov[row,a["order"][:,j]]
            ensure(int(np.bitwise_or.reduce(slot)) & ~int(a[prefix+"peaks"][j,2])==0,
                   "missing overflow flags")
    ensure((a["fouls"]>=0).all() and (a["gold_fouls"]>=0).all(),"negative warnings")
    candidate = np.stack([a["fouls"][j,:,side[j]] for j in row])
    ensure(np.array_equal(candidate,a["risk"]),"candidate warning mismatch")
    ensure(np.isin(a["gold_winner"],[-1,0,1]).all(),"invalid golden winner")
    expected = np.random.default_rng(seed+81).random((n,4)).argsort(1)
    ensure(np.array_equal(a["order"],expected),"wrong slot assignment")
    arm = np.column_stack((np.broadcast_to(np.arange(3),(n,3)),rep))
    ensure(np.array_equal(a["actual"],arm),"wrong branch identity")
    act = a["action"]
    ensure(np.isin(act[:,:,:3],np.arange(5)).all() and np.isin(act[:,:,3:],np.arange(3)).all(),"request ID")
    picked = np.take_along_axis(a["proposed"],arm[:,:,None,None],axis=-1)[...,0]
    ensure(np.array_equal(act[:,:,:3],picked),"request routing")
    ensure(not act[:,0,:3].any(),"reference made an intervention")
    ensure(np.isin(a["cart"],[0,1,2]).all() and not act[a["cart"]==0,1,:3].any(),"CART selection")
    # Equivalent controller leaves of the frozen depth-three model. Other
    # splits lead to only zero admissible gains or positive predicted risk.
    features = a["cart_x"]
    ensure(features.shape==(n,4) and np.isfinite(features).all(),"compact CART inputs")
    l,h,w,v = (features<=np.array([0.003750000149011612,-0.3557596951723099,
                                    0.35525666177272797,0.04118705354630947])).T
    restored = np.where(a["cart_fresh"],np.where(l&h,1,np.where(~l&~w&v,2,0)),0)
    ensure(np.array_equal(a["cart"],restored),"CART leaf")
    ensure(np.array_equal(a["gate"],act[:,2,0]>0) and not act[act[:,2,0]==0,2,:3].any(),"blind gating")
    valid = a["valid"].astype(bool)
    replayed = valid[row,rep]|valid[:,3]
    ensure(a["raw_match"][replayed].all(),"recorded trajectory drift")
    for name in ("score","regular","health","valid","risk","fouls","action","proposed","actual"):
        ensure(np.array_equal(a[name][row,rep][replayed],a[name][:,3][replayed]),"replay "+name)
    proof = dict(verified=int(replayed.sum()),invalid_both=int((~replayed).sum()),raw_equal=int(a["raw_match"].sum()),
                 replay_by_policy=np.bincount(rep[replayed],minlength=3).tolist(),regulation=n*4,
                 valid=int(valid.sum()),gold_invalid=int((a["gold_health"]!=0).sum()))
    same(proof,{k:meta[k] for k in proof},"replay counts")
    ensure(a["sources"].tolist()==meta["sources"],"source archive hashes")


def recount(a):
    """Resolve every match separately from integer goal counts, retaining two equal scenarios."""
    n,m = 576,384
    reg = np.zeros((n,4,6),int)
    world = np.zeros((n,4,2,6),int)
    valid = a["health"]==0
    good = valid.copy()
    for i in range(n):
        me = int(a["side"][i])
        for k in range(4):
            us,them = map(int,a["score"][i,k])
            win = us>them
            draw = us==them
            expected = -1 if draw else me if win else 1-me
            if valid[i,k]:
                ensure(int(a["regular"][i,k])==expected,"winner differs from goals")
            x = a["fouls"][i,k,me].astype(int)
            reg[i,k] = [win,draw,x.sum()>0,*x]
            for j in (0,1):
                world[i,k,j] = reg[i,k]
                if draw and i<m:
                    good[i,k] &= a["gold_health"][i,j]==0
                    winner = int(a["gold_winner"][i,j])
                    y = x+a["gold_fouls"][i,j,me]
                    world[i,k,j] = [winner==me,winner<0,y.sum()>0,*y]
    return dict(board=a["board"],external=np.arange(n)<m,regular=reg,world=world,
                healthy=good,reg_ok=valid)


def intervals(boards,values):
    rng = np.random.default_rng(610294)
    total = np.zeros((16384,3))
    cursor = count = 0
    for labels in boards:
        ids = np.unique(labels)
        n = len(ids)
        if n:
            vals = values[cursor:cursor+len(labels)]
            grouped = np.array([[np.sum(labels==b),*vals[labels==b].sum(0)] for b in ids])
            idx = rng.integers(0,n,(16384,n))
            # Cluster multiplicities keep every start and both golden outcomes together.
            freq = np.zeros_like(idx)
            np.add.at(freq,(np.arange(16384)[:,None],idx),1)
            total += freq @ grouped
            count += n
            cursor += len(labels)
    samples = total[:,1:]/total[:,0:1]
    cut = np.percentile(samples,[1.25,2.5,97.5,98.75],axis=0)
    return dict(boards=count,ci975=cut[[0,3],0].tolist(),ci95=cut[[1,2],0].tolist(),
                alert_ci975=cut[[0,3],1].tolist())


def report(groups,internal=False,only_reg=False,pair=0,coin=-1):
    slots = [0,pair] if pair else [0,1,2,3]
    select = [(part["external"]!=internal)&part["reg_ok" if only_reg else "healthy"][:,slots].all(1)
              for part in groups]
    ids = [g["board"][m] for g,m in zip(groups,select)]
    reg = np.concatenate([g["regular"][m] for g,m in zip(groups,select)])
    worlds = np.concatenate([g["world"][m] for g,m in zip(groups,select)])
    y = reg.astype(float) if only_reg else (worlds.mean(2) if coin<0 else worlds[:,:,coin].astype(float))
    w,t,a = y[:,:,0],y[:,:,1],y[:,:,2]
    n = len(w)
    output = dict(n=n,arms={},contrast={})
    for k in slots[:3]:
        name = NAMES[k]
        won,drew = float(w[:,k].sum()),float(t[:,k].sum())
        output["arms"][name] = dict(wins=won,ties=drew,losses=n-won-drew,win_rate=won/n,
            points=(won+drew/2)/n,alerts=float(a[:,k].sum()),events=y[:,k,3:].sum(0).tolist(),
            reg_wins=int(reg[:,k,0].sum()),gold_calls=0 if only_reg or internal else int(reg[:,k,1].sum()))
        if k:
            diff,risk = w[:,k]-w[:,0],a[:,k]-a[:,0]
            r = int((reg[:,k,0]-reg[:,0,0]).sum())
            c = intervals(ids,np.column_stack((diff,risk)))
            c.update(gain=float(diff.mean()),net_wins=float(diff.sum()),reg=r,from_gold=float(diff.sum()-r),
               net_alerts=float(risk.sum()),improved=int((diff>0).sum()),worse=int((diff<0).sum()),
               gained_weight=float(diff[diff>0].sum()),lost_weight=float(-diff[diff<0].sum()),
               new_alert_weight=float(risk[risk>0].sum()),cleared_alert_weight=float(-risk[risk<0].sum()))
            output["contrast"][name] = c
    return output


def verify(data,summary):
    ensure(str(data["seal"])==SEAL==summary["protocol"],"source seal")
    sets = {}
    for tag,seed in DOMAINS:
        d = {k[len(tag)+1:]:v for k,v in data.items() if k.startswith(tag+"_")}
        validate(d,seed,summary["proof"][tag])
        sets[tag] = recount(d)
    both = list(sets.values())
    output = dict(primary=report(both),selfplay=report(both,internal=True,only_reg=True),
       regulation=report(both,only_reg=True),coins=[report(both,coin=j) for j in range(2)],
       paired={NAMES[j]:report(both,pair=j) for j in (1,2)},
       **{k:report([v]) for k,v in sets.items()})
    output["passes"] = {k:bool(c["ci975"][0]>0 and c["net_alerts"]<=0)
                        for k,c in output["primary"]["contrast"].items()}
    same(output,{k:summary[k] for k in output},"rematch")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--sha256")
    args = p.parse_args()
    path = args.root/"evidence.npz"
    digest = sha256(path.read_bytes()).hexdigest()
    if args.sha256:
        ensure(digest==args.sha256.lower(),"evidence file hash")
    summary = json.loads((args.root/"summary.json").read_text("utf8"))
    ensure(digest==summary["evidence_sha"],"evidence binding")
    with np.load(path,allow_pickle=False) as f:
        r = verify(dict(f),summary)
    print("PASS",r["primary"]["n"],"paired starts, two equally weighted golden boards, 16384 cluster resamples")
    for key,row in r["primary"]["arms"].items():
        print(key,"win / tie / loss",row["wins"],row["ties"],row["losses"],"alert games",row["alerts"])
        if key!="whole":
            c = r["primary"]["contrast"][key]
            print(" delta %.3f pp, 97.5%% CI [%.3f, %.3f] pp, pass %s"%
                  (100*c["gain"],100*c["ci975"][0],100*c["ci975"][1],r["passes"][key]))
    print("Archive counts and recorded replay flags only. No GPU physics or policy inference.")
    print("SHA-256",digest)


if __name__=="__main__":
    main()
