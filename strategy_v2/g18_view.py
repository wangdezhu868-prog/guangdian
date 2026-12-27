"""Local interactive forecast-vs-observed replay for the 1536 held-out pairs."""
import argparse
from base64 import b64encode
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from strategy_v2.g18_run import OUT,ROOT,N,SEEDS,KEEP,read,put,sha,check,seal
from strategy_v2.g18_recount import verify
from strategy_v2.stable294_gold_view import pack

TEMPLATE=OUT/"template.html"
OFFSETS=(-2,-1,0,1,2,4,6,8,12,16)


def sample(z,route):
    i=np.arange(len(route))[:,None]
    steps=np.where(route>0,route,20)[:,None]+np.asarray(OFFSETS)[None]
    xy=pack(z["qpos"][i,steps])
    last=pack(z["settled_q"])
    live=z["active"][i,steps]
    cmd=z["cmd"][i,steps]
    side=z["side"][:,None]
    x,y=cmd[:,:,1,0]*(1-2*side),cmd[:,:,1,1]
    d=np.where(~live,5,np.where(x*x+y*y<.01,0,np.where(abs(x)>=abs(y),np.where(x<0,1,2),np.where(y<0,3,4))))
    row=np.zeros((len(route),len(OFFSETS)+1,73),dtype="<i2")
    row[:,:-1,0]=d
    row[:,:-1,1:69]=np.where(live[:,:,None],xy,last[:,None])
    row[:,-1,0]=5
    row[:,-1,1:69]=last
    row[:,:-1,69:]=np.rint(cmd.reshape(len(route),len(OFFSETS),4)*1000.)
    return row


def dataset(tag,q):
    info=q["proof"][tag]
    other={}
    records=[]
    for name in ("g18","ppo"):
        f=OUT/(tag+"_"+name+".npz")
        check(sha(f)==info[name]["digest"],"Changed raw "+name)
        with np.load(f,allow_pickle=False) as z:
            if name=="g18":
                other={k:z[k] for k in ("board","role","side","colors","route","offered","fast","expected","response")}
            records.append(sample(z,other["offered"]))
            ok=z["valid"].astype(bool)
            side=z["side"]
            winner=z["winner"]
            time=z["gold_time"]
            status=np.where(~ok,4,np.where(winner==side,0,np.where(winner>=0,1,np.where(time>0.,2,3))))
            other[name]=np.column_stack((status,time,z["foul_counts"][np.arange(N),side].sum(1)))
    return other,np.stack(records[::-1],1)


def encode_rows(z,tag):
    rows=[]
    for i,b in enumerate(z["board"]):
        def vals(name):
            return np.round(z[name][i].astype(float),5).tolist()
        rows.append(dict(board=int(b),side=int(z["side"][i]),role=KEEP[z["role"][i]],domain=tag,
           offer=int(z["offered"][i]),action=int(z["route"][i]),fast=int(z["fast"][i]),
           effect=vals("expected")[:2] if z["offered"][i] else None,
           forecast=vals("response") if z["offered"][i] else None,colors=z["colors"][i].tolist(),
           ppo=vals("ppo"),g18=vals("g18")))
    return rows


def page(root,rows,points,dry):
    a=np.concatenate(points)
    check(a.shape==(len(rows),2,len(OFFSETS)+1,73),"Frame count")
    data=dict(test=dry,roles=list(KEEP),rows=rows,ticks=list(OFFSETS),
        motion=b64encode(gzip.compress(a.astype("<i2").tobytes(),mtime=0)).decode("ascii"))
    temp=TEMPLATE.read_text("utf8")
    check(temp.count("__REPLAY__")==1,"Template")
    put(root/"review.html",temp.replace("__REPLAY__",json.dumps(data,separators=(",",":"),allow_nan=False)).encode("utf8"))


def build():
    manifest=read(OUT/"verified.json")
    check(seal()==manifest["protocol"],"Protocol")
    for k,h in manifest["files"].items():
        check(sha(OUT/k)==h,k)
    check(verify(OUT)==read(OUT/"recount.json"),"Recount")
    s=read(OUT/"report.json")
    rows=[]
    poses=[]
    for tag in SEEDS:
        data,motion=dataset(tag,s)
        rows.extend(encode_rows(data,tag))
        poses.append(motion)
    page(OUT,rows,poses,False)
    put(OUT/"view.json",dict(proof=sha(OUT/"verified.json"),template=sha(TEMPLATE),source=sha(Path(__file__)),html=sha(OUT/"review.html")))
    print("Offline paired view",len(rows),(OUT/"review.html").stat().st_size)


def fixture(root):
    # Generated positions are not retained. Reuse old gold trajectories and artificial outcomes to exercise filters.
    with np.load(OUT.parent/"stable294_gold/fixed_ppo.npz",allow_pickle=False) as f:
        z={k:f[k][:48] for k in ("qpos","settled_q","active","cmd","board","side","colors")}
    i=np.arange(48)
    z.update(role=i%4,offered=np.array([0,20,24,20])[i%4],route=np.array([0,20,24,0])[i%4],fast=10+i%2,
        expected=np.full((48,6),.016),response=np.full((48,42),.15),ppo=np.stack([i%2,6+i*.1,i%3],1),
        g18=np.stack([(i%2)^np.isin(i%4,[1,2]),6+i*.1,i%3],1))
    points=np.stack([sample(z,z["offered"])]*2,1)
    page(root,encode_rows(z,"fixed"),[points],True)


def browser(root):
    exe=os.environ.get("G17_BROWSER_PYTHON") or shutil.which("python") or sys.executable
    subprocess.run([exe,"-B",str(ROOT/"g18_browser.py"),str(root)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--browser",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        with TemporaryDirectory(dir=OUT) as tmp:
            fixture(Path(tmp))
            if args.browser:
                browser(Path(tmp))
    else:
        build()
        if args.browser:
            browser(OUT)
