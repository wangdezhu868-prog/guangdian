"""CPU recomputation, selection freeze and paired gold confirmation."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from strategy_v2.g3_report import compare,unpack
from strategy_v2.g4_lane import NAMES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"g4"


def load(f):
    return json.loads(f.read_text(encoding="utf8"))


def save(f,content):
    if f.exists() and load(f)!=content:
        raise ValueError("Previous report differs: "+str(f))
    f.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def domain(folder,tag):
    m=load(folder/"manifest.json")
    for path,h in m["sha256"].items():
        if digest(ROOT.parent/path)!=h:
            raise ValueError("Protocol changed: "+path)
    d=load(folder/(tag+".json"))
    shape=(len(m["arms"]),len(m["opponents"]),m["layouts"],2)
    common,p,risk,t=unpack(d,shape)
    valid=np.array(d["valid"],bool)
    if d["candidate_trackers"]!=0 or not np.array_equal(valid,np.array(d["health"])==0):
        raise ValueError("Sensors or health")
    w=np.array(d["winner"])
    touched=np.array(d["score"])>0
    r=np.where(touched.sum(1)==1,touched.argmax(1),-1)
    if not np.array_equal(w[valid],r[valid]):
        raise ValueError("Winner not reproduced by first-goal score")
    if (t<0).any() or (t>60.0001).any() or (t.ravel()[valid & (w>=0)]<=0).any():
        raise ValueError("Invalid event time")
    return common,p,risk,t,int(valid.sum()),valid.size


def summary(part):
    folders=[OUT/i for i in (["confirm","extra"] if part=="combined" else [part])]
    meta=[load(f/"manifest.json") for f in folders]
    arms=meta[0]["arms"]
    if any(m["arms"]!=arms or m["opponents"]!=meta[0]["opponents"] for m in meta):
        raise ValueError("Unpaired runs")
    seen=set()
    for m in meta:
        for s in m["seeds"]:
            seeds=set(range(s,s+m["layouts"]))
            if seeds & seen:
                raise ValueError("Duplicate layouts")
            seen|=seeds
    ds=[domain(f,k) for f in folders for k in ("standard","dr")]
    kept=np.stack([d[0] for d in ds])
    points,risk,time=(np.stack([d[i] for d in ds],axis=1) for i in (1,2,3))
    out=dict(total=sum(d[-1] for d in ds),valid=sum(d[-2] for d in ds),layouts=len(seen),
             hashes={str((f/k).relative_to(ROOT)):digest(f/k) for f in folders
                     for k in ("manifest.json","standard.json","dr.json")})
    for tag,sl in (("standard",slice(0,None,2)),("dr",slice(1,None,2)),("pooled",slice(None))):
        keep=kept[sl]
        stats=out[tag]={}
        for i,name in enumerate(arms):
            p=points[i,sl][keep]
            rk=risk[i,sl][keep]
            t=time[i,sl][keep]
            row=stats[name]=dict(n=p.size,wins=int((p==1).sum()),losses=int((p==0).sum()),
                      unresolved=int((p==.5).sum()),win_pct=round(100*float((p==1).mean()),3),
                      points_pct=round(100*float(p.mean()),3),risk=rk.sum((0,1)).tolist(),
                      risky_games=int(rk.any(-1).sum()),times={str(z):[
                          int(((t<=z)&(p==1)).sum()),int(((t<=z)&(p==0)).sum())]
                          for z in (4,5,6,7,8,10,15,30,60)})
            for j in range(min(i,2)):
                row["vs_"+arms[j]]=compare("wins",(points[j,sl]==1).astype(float),
                                            (points[i,sl]==1).astype(float),keep)
            print(part,tag,name,row["wins"],row["losses"],row["unresolved"],row["risky_games"],
                  row.get("vs_ppo",{}).get("delta_pp"),row.get("vs_ppo",{}).get("ci_pp"))
    return out


def choose(rows):
    return max(NAMES[2:],key=lambda x:(rows[x]["wins"],-rows[x]["risky_games"]))


def run(part):
    out=summary(part)
    dest=OUT/"combined.json" if part=="combined" else OUT/part/"summary.json"
    save(dest,out)
    if part=="dev":
        lock=OUT/"selection.json"
        m=load(OUT/"dev"/"manifest.json")
        hashes=dict(out["hashes"])
        for path in (dest,Path(__file__).resolve(),ROOT/"g3_report.py"):
            hashes[str(path.relative_to(ROOT))]=digest(path)
        result=dict(winner=choose(out["pooled"]),criterion=m["criterion"],hashes=hashes,
                    design="Two fixed new blocks confirm and extra. Primary = pooled pure wins vs PPO in combined. No reselection or early stopping. 8192 paired resamples within block and domain by layout.")
        save(lock,result)
        print("Locked",result["winner"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","confirm","extra","combined"))
    run(parser.parse_args().part)
