"""Offline audit of both experimental gold blocks including colors, sensors and training provenance."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from strategy_v2.g3_report import unpack,compare

OUT=Path(__file__).parent/"results"/"g3"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def check_hashes(m):
    for rel,h in m["sha256"].items():
        file=Path(rel) if Path(rel).is_absolute() else OUT.parents[2]/rel
        if sha256(file.read_bytes()).hexdigest()!=h:
            raise RuntimeError(f"{rel} changed")


def audit(test):
    tr=OUT/"train"
    training=load(tr/"manifest.json")
    check_hashes(training)
    seed_ranges=[range(lo,hi+1) for lo,hi in training["seed_ranges"]]
    used={s for rg in seed_ranges for s in rg}
    summary=load(tr/"summary.json")
    for key,d in summary["hashes"].items():
        assert sha256((tr/key).read_bytes()).hexdigest()==d
    log=load(tr/"train_log.json")
    assert len(log)==training["updates"] and all(v["golden"]==1 for v in log)
    assert sum(r["valid"] for r in log)==summary["valid"]
    assert sum(r["mirror_requested"] for r in log)==summary["mirror_requested"]
    assert len(used)==training["nworld"]*training["updates"]
    result={"training":summary,"tests":{}}
    for part in test:
        root=OUT/part
        m=load(root/"manifest.json")
        check_hashes(m)
        shape=(len(m["arms"]),len(m["sensors"]),len(m["opponents"]),m["layouts"],2)
        expected=load(root/"summary.json")
        details={}
        raw=[]
        for seed,tag in zip(m["seeds"],("standard","dr")):
            unique=set(range(seed,seed+m["layouts"]))
            assert not used.intersection(unique)
            used.update(unique)
            r=load(root/(tag+".json"))
            assert r["candidate_trackers"]==0
            valid=np.array(r["valid"],bool)
            w=np.array(r["winner"])
            time=np.array(r["gold_time"])
            assert np.all((time[valid]>=0.) & (time[valid]<=60.0001))
            assert (time[valid & (w>=0)]>0.).all()
            keep,p,f,t=unpack(r,shape)
            raw.append((keep,p,f,t))
            details[tag]=dict(total=len(valid),valid=int(valid.sum()),time_limit=int((valid & (time==0)).sum()),
                              simultaneous=int((valid & (w<0) & (time>0)).sum()))
            if part=="race":
                phase=np.array(r["lane_max_phase"])
                assert np.isin(phase,[0,1,2,3]).all()
                details[tag]["phase_counts"]=np.bincount(phase,minlength=4).tolist()
        for sid,sensor in enumerate(m["sensors"]):
            k=np.stack([v[0][sid] for v in raw])
            scores=np.stack([v[1][:,sid] for v in raw],1)
            data=expected["sensors"][sensor]["pooled"]
            counts={}
            for a,name in enumerate(m["arms"]):
                x=scores[a][k]
                win=int((x==1.).sum())
                assert data["arms"][name]["wins"]==win
                assert x.size==data["valid_common"]
                counts[name]=dict(wins=win,points=float(x.sum()))
            details[sensor]=dict(arms=counts,intermediate_vs_ppo=compare("points",scores[0],scores[1],k),
                primary_vs_ppo=compare("points",scores[0],scores[-1],k))
            assert details[sensor]["primary_vs_ppo"]==data["comparisons"]["ppo"]["points"]
        result["tests"][part]=details
    dest=OUT/("audit.json" if "race" in test else "test_audit.json")
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(dest)
    print(result["tests"][test[-1]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--with-race",action="store_true")
    audit(["test","race"] if p.parse_args().with_race else ["test"])
