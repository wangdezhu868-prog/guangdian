"""Gold sensitivity under the two *observed* baseline repeats. Not a confidence interval."""
from pathlib import Path
import csv,json
from hashlib import sha256
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/reply294"
def eval_pair(rows,left,right):
    def selected(r,k,j):
        arm=r[k+"_arm"]
        replay="repeat" if arm=="ppo" and j else k
        return int(r[replay+"_outcome"]=="win")
    d=np.asarray([[selected(r,left,j)-selected(r,right,j) for j in (0,1)] for r in rows],int)
    return dict(n=len(d),original=int(d[:,0].sum()),repeat=int(d[:,1].sum()),
        worst=int(d.min(1).sum()),best=int(d.max(1).sum()),either=int((d[:,0]!=d[:,1]).sum()),
        always_improve=int((d.min(1)>0).sum()),always_lose=int((d.max(1)<0).sum()),
        mean_over_two=float(d.sum()*.5))
def run():
    p=ROOT/"results/g15/pairs.csv"
    with p.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    assert len(rows)==1920 and all(r["included"]=="1" for r in rows)
    report=dict(file=sha256(p.read_bytes()).hexdigest())
    for name,block in [("all",rows),("nominal",[r for r in rows if r["domain"]=="main"]),
                       ("random",[r for r in rows if r["domain"]=="random"]),
                       ("delay",[r for r in rows if int(r["delay"])>0])]:
        report[name]={}
        for l,r in (("keep","vision"),("keep","ppo"),("vision","ppo"),("extra","ppo"),("extra","vision")):
            report[name][l+"_"+r]=eval_pair(block,l,r)
    assert report["all"]["keep_vision"]["original"]==7 and report["all"]["keep_ppo"]["original"]==2
    k=OUT/"bounds.json"
    if k.exists():assert report==json.loads(k.read_text("utf8"))
    else:k.write_text(json.dumps(report,indent=2),"utf8")
    print(json.dumps(report["all"]["keep_vision"]))
if __name__=="__main__":run()
