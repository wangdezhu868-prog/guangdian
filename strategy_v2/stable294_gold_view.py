"""Pack all external pairs into a single local HTML. Pre-command positions and final event only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
from base64 import b64encode
import numpy as np
from strategy_v2.stable294_gold import OUT,ROOT,N,ROLES,ARMS,SETS,seal,load,put,digest,check
from strategy_v2.stable294_gold_recount import recount

TICKS=(0,8,15,18,19,20,21,22,23,24,25,26,27,28,30,32,34,36,38,40,43,46,50,54,60,70,80,100,130,160,200,300,399)
CHUNK=24
TEMPLATE=ROOT/"stable294_gold_view.html"


def pack(q):
    xy=q[...,4:].reshape(*q.shape[:-1],32,3)[...,:2]
    p=np.concatenate((q[...,:4],xy.reshape(*q.shape[:-1],64)),axis=-1)
    return np.rint(1000.*p).astype("<i2")


def extract(tag,info):
    a=np.zeros((N,2,len(TICKS)+1,75),dtype="<i2")
    colors=None
    for j,arm in enumerate(ARMS):
        f=OUT/(tag+"_"+arm+".npz")
        check(digest(f)==info[arm]["raw"],"Raw trace digest")
        with np.load(f,allow_pickle=False) as z:
            if colors is None:
                colors=z["colors"]
            check(np.array_equal(colors,z["colors"]),"Piece identity mismatch")
            a[:,j,:-1,0]=z["active"][:,TICKS]
            a[:,j,-1,0]=2
            a[:,j,:-1,1:69]=pack(z["qpos"][:,TICKS])
            a[:,j,-1,1:69]=pack(z["settled_q"])
            a[:,j,:-1,69:73]=np.rint(1000.*z["cmd"][:,TICKS].reshape(N,len(TICKS),4))
            a[:,j,:-1,73:75]=z["skill"][:,TICKS]
    return a,colors


def encode(a):
    return [b64encode(gzip.compress(a[i:i+CHUNK].tobytes(),compresslevel=4,mtime=0)).decode("ascii")
            for i in range(0,len(a),CHUNK)]


def summary(r,colors,i):
    d={"id":i,"board":int(r["board"]),"domain":r["domain"],"op":r["role"],"side":int(r["side"]=="white"),
       "route":int(r["route"]),"colors":colors.tolist()}
    for name in ("whole","safe_net"):
        d[name]={k:int(r[name+"_"+k]) for k in ("valid","for","against","draw","reg","warn")}
    d["gold"]=[{**{k:int(r[arm+"_"+k]) for k in ("valid","win","own","rival","warn")},
                   "t":float(r[arm+"_time"])} for arm in ARMS]
    return d


def page(root,rows,pages,dry):
    obj=dict(test=dry,rows=rows,pages=pages,ticks=list(TICKS),roles=list(ROLES),chunk=CHUNK)
    html=TEMPLATE.read_text("utf8")
    check(html.count("__PAYLOAD__")==1,"Template")
    put(root/"review.html",html.replace("__PAYLOAD__",json.dumps(obj,separators=(",",":"),allow_nan=False)).encode("utf8"))


def make():
    checked=load(OUT/"verified.json")
    for k,v in checked["files"].items():
        check(digest(OUT/k)==v,k)
    report=load(OUT/"report.json")
    check(report["protocol"]==seal(),"Trial registration")
    check(recount(OUT)==load(OUT/"recount.json"),"Independent count")
    with (OUT/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        source=list(csv.DictReader(f))
    rows=[]
    pages=[]
    for n,tag in enumerate(SETS):
        a,colors=extract(tag,report["archive"][tag])
        rows.extend(summary(source[i+n*N],c,i+n*N) for i,c in enumerate(colors))
        pages.extend(encode(a))
    check(len(rows)==2*N and len(pages)*CHUNK==len(rows),"Unexpected sample size")
    page(OUT,rows,pages,False)
    from strategy_v2.stable294_gold_reaction import process
    process()
    put(OUT/"view.json",dict(source=digest(Path(__file__)),template=digest(TEMPLATE),file=digest(OUT/"review.html"),
        rows=len(rows),report=digest(OUT/"report.json"),ticks=list(TICKS),reactions=digest(OUT/"reactions.json"),
        markdown=digest(OUT/"reactions.md"),reaction_source=digest(ROOT/"stable294_gold_reaction.py")))
    print("Saved",OUT/"review.html",(OUT/"review.html").stat().st_size)


def fixture(tmp):
    # Temporary format check only. The dashboard carries a visible test label.
    from strategy_v2.stable294_gold_eval import prior,gold_table,attach,csvbytes
    ref=prior("fixed")
    raw=gold_table("fixed",ref,ref)
    attach("fixed",raw)
    ids=np.flatnonzero(raw["whole_draw"])[:2*CHUNK]
    short={k:q[ids].copy() for k,q in raw.items()}
    short["vision_win"]=~short["ppo_win"]
    short["route"]=np.where(np.arange(len(ids))%2,20,24)
    tab=list(csv.DictReader(csvbytes(short).decode("utf-8-sig").splitlines()))
    with np.load(ROOT/"results/g16/main_A.npz") as z:
        colors=z["colors"][:len(ids)]
        poses=z["q0"][:len(ids)]
    a=np.zeros((len(ids),2,len(TICKS)+1,75),dtype="<i2")
    a[:,:,:,0]=1
    a[:,:,:,1:69]=pack(poses)[:,None,None,:]
    a[:,:,-1,0]=2
    rows=[summary(r,c,i) for i,(c,r) in enumerate(zip(colors,tab))]
    page(tmp,rows,encode(a),True)


def browser(root):
    exe=os.environ.get("G17_BROWSER_PYTHON") or shutil.which("python") or sys.executable
    subprocess.run([exe,"-B",str(ROOT/"stable294_gold_browser.py"),str(root)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    if args.self_test:
        with TemporaryDirectory(dir=OUT) as f:
            fixture(Path(f))
            if args.browser:
                browser(Path(f))
        print("Isolated fixture tested, no mock result retained")
    else:
        make()
        if args.browser:
            browser(OUT)
