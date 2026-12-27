"""Out-of-sample G17 transfer into the locked stable294 regulation+gold draw schedule.

Registration, rechecks and estimator use NumPy only. Only the explicit collect command starts CUDA.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"results/stable294"
OUT=ROOT/"results/stable294_gold"
VIS=ROOT/"results/g17"
REF="e6aa3e4feac641caca58b6480735aba0f0382f553b72ebab1f6b2bc3b7f3540e"
SETS={"fixed":(35100000,False,96),"noise":(35110000,True,96)}
ROLES=("buzzer","br3","ppo","raid","br2","shadow","mirror","defender")
ARMS=("ppo","vision")
N=1536
KEYS=("score","winner","valid","health","foul_counts","gold_time","skill_usage")
BOOT=16384
SEED=361810
LOCK=OUT/"registration.json"


def check(ok,detail):
    if not ok:
        raise ValueError(detail)


def digest(file):
    h=hashlib.sha256()
    with Path(file).open("rb") as f:
        for line in iter(lambda:f.read(1<<20),b""):
            h.update(line)
    return h.hexdigest()


def read(file):
    return Path(file).read_text("utf8")


def load(file):
    return json.loads(read(file))


def put(file,body):
    file=Path(file)
    if not isinstance(body,bytes):
        body=json.dumps(body,ensure_ascii=False,indent=2,allow_nan=False).encode("utf8")
    if file.exists():
        check(file.read_bytes()==body,"Sealed content changed "+str(file))
    else:
        with file.open("xb") as f:
            f.write(body)


def prior(tag):
    p=load(SRC/(tag+"_gold.json"))
    seed,noise,n=SETS[tag]
    check((p["seed"],p["n"],p["dr"],p["rivals"],p["plan"])==
          (seed+800000,n,noise,list(ROLES),digest(SRC/"design.json")),tag+" old gold registration")
    check(set(p["result"])==set(KEYS),tag+" fields")
    q={k:np.asarray(v) for k,v in p["result"].items()}
    check(all(len(v)==N for v in q.values()) and q["valid"].all() and not q["health"].any(),"Reference invalid")
    for name,h in p["sha"].items():
        check(digest(ROOT.parent/name)==h,"PPO source "+name)
    return q


def plan():
    g=load(VIS/"plan.json")
    check(digest(VIS/"plan.json")==REF==load(VIS/"preflight.json")["protocol"],"G17 protocol")
    for k,h in g["weighted"].items():
        check(digest(VIS.parent/k)==h,"Model "+k)
    for k,h in g["source"].items():
        check(digest(ROOT/k)==h,"G17 code "+k)
    d=load(SRC/"design.json")
    check(d["sets"]=={k:list(v) for k,v in SETS.items()} and d["roles"][:8]==list(ROLES),"Schedule")
    check(d["engine"]==g["engine"] and load(SRC/"comparison.json")["protocol"]==digest(SRC/"design.json"),"Stable engine")
    for tag in SETS:
        prior(tag)
    source=("stable294_gold","stable294_gold_gpu","stable294_gold_eval","stable294_trial","stable294_engine",
            "arena_v2","skills","closing","pulse_arena","strategy_trials","match_runner","g17_live","g15_live")
    return dict(archive={k:digest(SRC/k) for k in ("fixed_gold.json","noise_gold.json","design.json","comparison.json")},
        code={k:digest(ROOT/(k+".py")) for k in source},g17=REF,weights=g["weighted"],engine=d["engine"],
        roles=list(ROLES),sets=d["sets"],gold_offset=800000,dr_seed=13850,worlds=N,boot=[SEED,BOOT],
        scope="Existing paired stable294 boards, not a new blind trial. No retraining. Independent period reset, 60s first score. Shared localization, camera on candidate, lidar on rival, 294mm. Original trial / ClosingSkills / all 8 roles including BR2 aliases.",
        intervention="Fixed G17 at t20 or, absent early intervention, t24. Every external start rerun as original PPO and G17 separately in unchanged 1536-world batches. No reuse of scores from the other controller.",
        audit="Require exact match with all seven original PPO fields and identical prefix before any change. Check non-intervention trajectories. Reject any divergence, never delete a discrepant pair. Preserve full per-turn motion and both outcomes.",
        primary="Both domains pooled, actual full match pure win difference with whole regulation held fixed and G17 vs PPO on tied regulation only. Count unmatched draws and no goal as nonwins. No auto-deployment. All-regular-valid starts on that same path, with any invalidities and worst-case bounds reported. Full alert = own regular or, on valid regulation draws, own gold flags.",
        secondary="safe_net same comparison, matched whole vs safe_net, shared-regulation-valid, all gold, by domain/role/color, deduplicated six gold roles. Exploratory only. Report all 3072 including invalid status. Any invalid gold result blocks positive conclusion.",
        inference="Cluster on base board within domain. Resample 96 layouts in each domain 16384 times. Never treat the 16 starts per layout or the two regulation plans as independent. 95% paired percentile intervals.")


def seal():
    reg=plan()
    check(load(LOCK)==reg,"Registration drift")
    return digest(LOCK)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["lock","dry","collect","fixed","noise","audit","final"])
    task=parser.parse_args().task
    if task=="lock":
        OUT.mkdir(exist_ok=True)
        put(LOCK,plan())
        print("stable294_gold registered",seal())
        return
    from strategy_v2.stable294_gold_eval import review,dry_run
    if task=="dry":
        dry_run()
        return
    protocol=seal()
    if task in ("collect","fixed","noise"):
        for tag in SETS if task=="collect" else (task,):
            env=dict(os.environ,OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONUTF8="1")
            subprocess.run([sys.executable,"-B","-u","-m","strategy_v2.stable294_gold_gpu",tag],
                           cwd=ROOT.parent,env=env,check=True)
        print("GPU released. CPU review may run separately.",flush=True)
        return
    review(protocol,final=task=="final")


if __name__=="__main__":
    main()
