"""Attribution audit of two unchanged G15 PPO branches. No access to live systems."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results/g15"
OUT=ROOT/"results/reply294"
def read(p):return json.loads(p.read_text("utf8"))
def diff(a,b):return np.any((a!=b).reshape(*a.shape[:2],-1),-1)
def load(tag):
    path=BASE/(tag+".npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==read(path.with_suffix(".json"))["digest"]
    with np.load(path) as z:d=dict(z)
    assert d["prefix"][0]==d["prefix"][1] and d["valid"][:2].all()
    a,b=d["winner"][:2]
    times=np.r_[np.arange(12,47),np.arange(48,101,2)]
    def both(k,h):
        return np.concatenate([d[k][:2],d[h][:2]],axis=2)
    live=both("active","later_live").astype(bool)
    alive=live.all(0)
    def first(mask):
        return np.where(mask.any(1),times[mask.argmax(1)],-1)
    def gap(k):
        a,b=k
        return np.linalg.norm(a-b,axis=-1)
    def loc(q):
        return np.concatenate((q[...,:4].reshape(*q.shape[:-1],2,2),q[...,4:].reshape(*q.shape[:-1],32,3)[...,:2]),-2)
    q=loc(both("qpos","later_q"))
    cmd=both("cmd","later_cmd")
    skills=both("skills","later_skill")
    end=first(diff(*live))
    pos=gap(q).max(2)
    mov=gap(cmd).max(2)
    assert (pos[:,times==24]==0).all()
    assert not d["override"][:2].any()
    rec=dict(board=d["board"],side=d["side"],opponent=d["opponent"],winner1=a,winner2=b,flip=(a==d["side"])!=(b==d["side"]),
        pos_start=first((pos>0)&alive),cmd_start=first((mov>0)&alive),pos_1mm=first((pos>=.001)&alive),
        cmd_50=first((mov>.05)&alive),skill=first(diff(*skills)&alive),live_gap=end,
        pos25_um=np.rint(pos[:,13]*1.e6).astype(int),cmd24_um=np.rint(mov[:,12]*1.e6).astype(int))
    return rec
def summarize(data):
    n=len(data["flip"]);out={}
    for name,mask in (("all",np.ones(n,bool)),("flip",data["flip"].astype(bool))):
        s=dict(n=int(mask.sum()))
        for k in ("pos_start","cmd_start","pos_1mm","cmd_50","skill","live_gap"):
            u=data[k][mask];v=u[u>=0]
            s[k]=dict(n=len(v),earliest=int(min(v)) if len(v) else None,median=float(np.median(v)) if len(v) else None,
                   by24=int((v<=24).sum()),by25=int((v<=25).sum()),by46=int((v<=46).sum()))
        a,b=[np.where(data[k][mask]>=0,data[k][mask],1000) for k in ("pos_start","cmd_start")]
        s["first_obs"]=[int((a<b).sum()),int((b<a).sum()),int(((a==b)&(a<1000)).sum()),int(((a==1000)&(b==1000)).sum())]
        out[name]=s
    return out
def run():
    tags=read(BASE/"plan.json")["seeds"]
    path=OUT/"drift.csv"
    k=OUT/"drift.json"
    if not path.exists():
        tables={tag:load(tag) for tag in tags}
        with path.open("x",encoding="utf-8",newline="") as f:
            w=csv.writer(f);w.writerow(["batch",*next(iter(tables.values())).keys()])
            for tag,d in tables.items():
                for row in zip(*d.values()):w.writerow([tag,*[int(v) for v in row]])
    rows=np.genfromtxt(path,delimiter=",",names=True,dtype=None,encoding="utf8")
    stat=dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),all=summarize(rows),by_batch={tag:summarize(rows[rows["batch"]==tag]) for tag in tags})
    assert stat["all"]["flip"]["n"]==168
    if k.exists():assert read(k)==stat
    else:k.write_text(json.dumps(stat,indent=2),"utf8")
    print(json.dumps(stat["all"]["flip"]))
if __name__=="__main__":run()
