"""Independent small-record audit. Python and NumPy only, no project imports.

Source after the final summary exists
    python -I -B strategy_v2/finish294_recheck.py pack
Offline
    python -I -B strategy_v2/finish294_recheck.py verify [--root PATH] [--sha256 HASH]

Keep evidence.npz and summary.json in the same folder. This checks paired
game accounting and bootstrap intervals. It cannot recreate the GPU, infer
model inputs, verify raw replay frames or authenticate a self-supplied bundle.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCES = {"fixed":53010000,"noise":53020000}
NAMES = ("whole","cart36","blind36")
SEAL = "d38d9f673a9c3b00adab5678b9bdeaed411f5bcae196f2acadd8501737b71554"
REG = ("board","role","side","repeat","score","regular","health","valid","risk",
       "fouls","action","raw_match","peaks")
GOLD = ("board","winner","valid","health","foul_counts","peaks")
DEFAULT = Path(__file__).resolve().parent/"results/finish294/deployment"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text("utf8"))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def same(observed,reference,key):
    if isinstance(observed,dict):
        check(isinstance(reference,dict) and set(observed)==set(reference),key+" keys")
        for k,v in observed.items():
            same(v,reference[k],key+"/"+k)
    elif isinstance(observed,list):
        check(isinstance(reference,list) and len(observed)==len(reference),key+" length")
        for j,v in enumerate(observed):
            same(v,reference[j],key+"/"+str(j))
    elif isinstance(observed,float):
        check(abs(observed-reference)<=1.e-12,key+" numeric mismatch")
    else:
        check(observed==reference,key+" differs")


def extract(root):
    check(sha(root/"seal.json")==SEAL,"deployment seal")
    check(sha(root/"plan.json")==load(root/"seal.json")["plan"],"pre-registered design")
    result = {"version":np.array(1),"summary_sha":np.array(sha(root/"summary.json")),
              "seal":np.array(SEAL)}
    for tag in SOURCES:
        for kind,fields,prefix in (("play",REG,""),("gold",GOLD,"g_")):
            p = root/tag/(kind+".npz")
            meta = load(p.with_suffix(".json"))
            check(meta["sha"]==SEAL and meta["tag"]==tag and meta["kind"]==kind,tag+kind+" provenance")
            check(sha(p)==meta["data_sha"],tag+kind+" source hash")
            base = tag+"_"+prefix
            result[base+"sha"] = np.array(meta["data_sha"])
            with np.load(p,allow_pickle=False) as f:
                for k in fields:
                    result[base+k] = f[k]
    return result


def domain(data,tag,proof):
    d = {k[len(tag)+1:]:v for k,v in data.items() if k.startswith(tag+"_")}
    n,m = 576,384
    i,s = np.arange(n),np.arange(n)%2
    board = SOURCES[tag]+i//2%24
    replay = (i//2%24)%3
    for k,ref in (("board",board),("side",s),("role",i//48),("repeat",replay),
                  ("g_board",board[:m]+800000)):
        check(np.array_equal(d[k],ref),tag+" "+k)
    check(str(d["sha"])==proof["regular_sha"] and str(d["g_sha"])==proof["gold_sha"],tag+" source binding")
    for k,shape in dict(score=(n,4,2),regular=(n,4),health=(n,4),valid=(n,4),
            risk=(n,4,3),fouls=(n,4,2,3),action=(n,4,6),raw_match=(n,),g_valid=(m,),
            g_winner=(m,),g_health=(m,),g_foul_counts=(m,2,3),peaks=(4,3),g_peaks=(3,)).items():
        check(d[k].shape==shape and d[k].dtype.kind in "biu",tag+" "+k+" shape or type")
    valid = d["health"]==0
    gv = d["g_health"]==0
    check(np.array_equal(d["valid"],valid) and np.array_equal(d["g_valid"],gv),tag+" health flags")
    check(np.isin(d["g_winner"],[-1,0,1]).all(),tag+" gold winner")
    check((d["fouls"]>=0).all() and (d["g_foul_counts"]>=0).all(),tag+" negative alerts")
    check(np.array_equal(d["risk"],d["fouls"][i[:,None],np.arange(4)[None],s[:,None]]),tag+" warning side")
    paired = valid[i,replay]|valid[:,3]
    check(d["raw_match"][paired].all(),tag+" recorded replay flag")
    for k in ("score","health","regular","valid","risk","fouls","action"):
        check(np.array_equal(d[k][i,replay][paired],d[k][:,3][paired]),tag+" replay "+k)
    actions = d["action"]
    check(not actions[:,0,:3].any() and not actions[actions[:,2,0]==0,2,1:3].any(),tag+" gate")
    check(np.isin(actions[:,:,:3],np.arange(5)).all() and
          np.isin(actions[:,:,3:],np.arange(3)).all(),tag+" actions")
    score = d["score"]
    lead = score[:,:,0]-score[:,:,1]
    expected = np.where(lead==0,-1,np.where(lead>0,s[:,None],1-s[:,None]))
    check(np.array_equal(d["regular"][valid],expected[valid]),tag+" regular winner")
    gold = (lead[:m]==0)&valid[:m]
    healthy = valid.copy()
    healthy[:m] &= ~gold|gv[:,None]
    final = expected.copy()
    final[:m] = np.where(gold,d["g_winner"][:,None],expected[:m])
    warns = d["risk"].astype(np.int64)
    warns[:m] += gold[:,:,None]*d["g_foul_counts"][i[:m],s[:m]][:,None,:]
    active = healthy.all(1)&(i<m)
    details = dict(peak=d["peaks"].max(0).tolist(),gold_peak=d["g_peaks"].tolist(),
        valid=int(valid.sum()),regulation=valid.size,verified=int(paired.sum()),
        invalid_both=int((~paired).sum()),raw_equal=int(d["raw_match"].sum()),
        replay_by_policy=np.bincount(replay[paired],minlength=3).tolist(),
        gold_calls=int(gold[:,:3].sum()),gold_invalid=int((~gv).sum()),
        blind_open=int((actions[active,2,0]!=0).sum()),blind_closed=int((actions[active,2,0]==0).sum()),
        blind_late_after_closed=0,
        same_policy_pairs=sum(int((valid[:,a]&valid[:,b]&
              (actions[:,a]==actions[:,b]).all(1)).sum()) for a,b in ((0,1),(0,2),(1,2))))
    same(details,{k:proof[k] for k in details},tag+" counts")
    return dict(board=board,external=i<m,valid=healthy,reg_valid=valid,win=final==s[:,None],
        tie=final==-1,alert=warns.sum(2)>0,warnings=warns,reg_win=lead>0,reg_tie=lead==0,
        reg_alert=d["risk"].sum(2)>0,action=actions)


def comparison(domains,delta):
    # Pool game counts after resampling entire layouts independently per domain.
    rng = np.random.default_rng(470)
    total,count = np.zeros(16384),np.zeros(16384)
    boards = offset = 0
    for ids in domains:
        unique,b = np.unique(ids,return_inverse=True)
        n = len(unique)
        boards += n
        if n:
            sample = rng.integers(n,size=(16384,n))
            part = delta[offset:offset+len(ids)]
            total += np.bincount(b,weights=part)[sample].sum(axis=1)
            count += np.bincount(b)[sample].sum(axis=1)
            offset += len(ids)
    check(offset==len(delta) and (count>0).all(),"bootstrap denominator")
    q = np.percentile(total/count,[1.25,2.5,97.5,98.75])
    return dict(boards=boards,ci95=q[[1,2]].tolist(),ci975=q[[0,3]].tolist(),
                gain=float(delta.mean()),plus=int((delta>0).sum()),minus=int((delta<0).sum()))


def table(datasets,external=True,regular=False,pair=None):
    pre = "reg_" if regular else ""
    slots = [0,pair] if pair is not None else [0,1,2,3]
    masks = [(d["external"]==external)&d[pre+"valid"][:,slots].all(1) for d in datasets]
    def cat(key):
        return np.concatenate([d[key][m] for d,m in zip(datasets,masks)])
    board_sets = [d["board"][m] for d,m in zip(datasets,masks)]
    win,tie,alert = [cat(pre+k) for k in ("win","tie","alert")]
    action = cat("action")[:,:,:3]
    n = len(win)
    rows,contrasts = {},{}
    if n:
        for j in slots[:3]:
            s = NAMES[j]
            w,t = int(win[:,j].sum()),int(tie[:,j].sum())
            row = dict(win=w,tie=t,loss=n-w-t,rate=w/n,points=(w+t*.5)/n,alerts=int(alert[:,j].sum()),
                interventions=np.bincount(np.count_nonzero(action[:,j],axis=1),minlength=4).tolist(),
                choices=[np.bincount(col,minlength=5).tolist() for col in action[:,j].T])
            if not regular:
                row.update(warnings=cat("warnings")[:,j].sum(0).tolist(),
                           regulation_draws=int(cat("reg_tie")[:,j].sum()))
            rows[s] = row
            if j:
                v = comparison(board_sets,win[:,j].astype(int)-win[:,0])
                v.update(new=int((alert[:,j]&~alert[:,0]).sum()),cleared=int((~alert[:,j]&alert[:,0]).sum()))
                contrasts[s] = v
    return dict(n=n,arms=rows,contrast=contrasts)


def verify(root,data,verbose=True):
    check(int(data["version"])==1 and str(data["seal"])==SEAL,"wrong experiment")
    check(str(data["summary_sha"])==sha(root/"summary.json"),"summary checksum")
    ref = load(root/"summary.json")
    check(ref["protocol"]==SEAL,"summary references another protocol")
    sets = {k:domain(data,k,ref["proof"][k]) for k in SOURCES}
    all_games = list(sets.values())
    result = dict(primary=table(all_games),regulation=table(all_games,regular=True),
       selfplay=table(all_games,external=False,regular=True),
       paired={NAMES[j]:table(all_games,pair=j) for j in (1,2)},
       **{k:table([d]) for k,d in sets.items()})
    result["promote"] = {k:v["ci975"][0]>0 and v["new"]<=v["cleared"]
                         for k,v in result["primary"]["contrast"].items()}
    same(result,{k:ref[k] for k in result},"outcomes")
    if verbose:
        print("PASS   paired external games",result["primary"]["n"],"  16384 layout resamples")
        for name,row in result["primary"]["arms"].items():
            print(name,"W/D/L",row["win"],row["tie"],row["loss"],"alert games",row["alerts"])
            if name in result["promote"]:
                v = result["primary"]["contrast"][name]
                print("   delta %.3f pp   97.5%% CI [%.3f, %.3f] pp   promote %s"%
                    (100*v["gain"],100*v["ci975"][0],100*v["ci975"][1],result["promote"][name]))
        print("Scope: archived counts and replay flags only; no physics or model rerun.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("pack","verify"),nargs="?",default="verify")
    parser.add_argument("--root",type=Path,default=DEFAULT)
    parser.add_argument("--sha256")
    opt = parser.parse_args()
    root = opt.root
    if not (root/"summary.json").is_file():
        raise SystemExit("Missing completed finish294 deployment summary.json in "+str(root))
    file = root/"evidence.npz"
    if opt.task=="pack":
        data = extract(root)
        verify(root,data,False)
        if not file.exists():
            with file.open("xb") as out:
                np.savez_compressed(out,**data)
        else:
            with np.load(file,allow_pickle=False) as f:
                check(set(f.files)==set(data) and all(np.array_equal(f[k],v) for k,v in data.items()),
                      "existing evidence differs")
    digest = sha(file)
    if opt.sha256:
        check(digest.lower()==opt.sha256.lower(),"evidence checksum")
    with np.load(file,allow_pickle=False) as f:
        verify(root,dict(f))
    print("Evidence SHA-256",digest)


if __name__=="__main__":
    main()
