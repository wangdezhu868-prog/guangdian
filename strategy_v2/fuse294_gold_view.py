"""Separate HTML replay filtered by actual regulation draws. Never affects registration or decisions."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys
import numpy as np
import gzip
import json
from base64 import b64encode
from strategy_v2.fuse294_gold import OUT,G18,SRC,ROOT,N,KEEP,PLANS,SEEDS,sha,put,read,check,seal
from strategy_v2.g18_view import sample,encode_rows,OFFSETS
from strategy_v2.fuse294_gold_recount import recount


def collect(tag,r,test):
    pieces=[]
    rows_data={}
    folder=G18 if test else OUT
    n=N//2 if test else N
    if test:
        ids=np.arange(n)[None,:].reshape(4,192)[[3,2,0,3,1,3,1,1]].reshape(-1)
    else:
        ids=np.arange(n)
    for arm in ("g18","ppo"):
        f=folder/(tag+"_"+arm+".npz")
        check(sha(f)==r["proof"][tag][arm]["digest"],"Raw digest")
        with np.load(f,allow_pickle=False) as z:
            if arm=="g18":
                rows_data={k:z[k] for k in ("board","role","side","colors","route","offered","fast","expected","response")}
                # G18 encoder fills a four-role placeholder. Replace it with the real eight-role field below.
                rows_data["role"]=np.zeros(n,int)
            pieces.append(sample(z,rows_data["offered"])[ids])
            status=np.where(z["winner"]==z["side"],0,np.where(z["winner"]>=0,1,np.where(z["gold_time"]>0,2,3)))
            rows_data[arm]=np.column_stack((status,z["gold_time"],z["foul_counts"][np.arange(n),z["side"]].sum(1)))
    rows=encode_rows(rows_data,tag)
    return [dict(rows[i]) for i in ids],np.stack(pieces[::-1],1)


def build(root,test):
    if test:
        from strategy_v2.fuse294_gold_eval import gold,regular,old
        report=read(G18/"report.json")
        table=[]
        for tag in SEEDS:
            p=old(tag)
            d=regular(tag,gold(tag,p,p))
            table.extend([{k:int(v[i]) for k,v in d.items()} for i in range(N)])
    else:
        proof=read(OUT/"verified.json")
        check(seal()==proof["protocol"],"Design")
        for k,h in proof["files"].items():
            check(sha(OUT/k)==h,"File "+k)
        check(recount(OUT)==read(OUT/"recount.json"),"CSV integrity")
        report=read(OUT/"report.json")
        with (OUT/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
            table=list(csv.DictReader(f))
    rows=[]
    phases=[]
    for domain,tag in enumerate(SEEDS):
        sample_rows,motion=collect(tag,report,test)
        for i,q in enumerate(sample_rows):
            record=table[domain*N+i]
            role=int(record["role"])
            q["role"]=KEEP[role]
            if test:
                q["board"]=int(record["gold_board"])
            check(q["board"]==int(record["gold_board"]) and q["side"]==int(record["side"]),"Row identity")
            for plan in PLANS:
                q[plan]={k:int(record[plan+"_"+k]) for k in ("reg","valid","draw","own","rival","warn")}
            rows.append(q)
        phases.append(motion)
    packed=gzip.compress(np.concatenate(phases).astype("<i2").tobytes(),mtime=0,compresslevel=4)
    obj=dict(test=test,rows=rows,roles=list(KEEP),ticks=list(OFFSETS),motion=b64encode(packed).decode("ascii"))
    template=OUT/"template.html"
    text=template.read_text("utf8")
    check(text.count("__REPLAY__")==1,"Payload")
    data=text.replace("__REPLAY__",json.dumps(obj,allow_nan=False,separators=(",",":"))).encode("utf8")
    put(root/"review.html",data)
    if not test:
        put(root/"view.json",dict(template=sha(template),verified=sha(root/"verified.json"),file=sha(root/"review.html"),
            source=sha(Path(__file__)),records=len(rows),g18=sha(ROOT/"g18_view.py")))
    print("Offline draw replay",len(rows),len(data),"fixture",test,flush=True)


def browser(root):
    exe=os.environ.get("G17_BROWSER_PYTHON") or shutil.which("python") or sys.executable
    subprocess.run([exe,"-B",str(ROOT/"fuse294_gold_browser.py"),str(root)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--browser",action="store_true")
    args=p.parse_args()
    if args.self_test:
        with TemporaryDirectory(dir=OUT) as temp:
            build(Path(temp),True)
            if args.browser:
                browser(Path(temp))
    else:
        build(OUT,False)
        if args.browser:
            browser(OUT)
