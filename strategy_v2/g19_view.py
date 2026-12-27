"""Portable G19 training replay. Loads only verified CPU archives, no rollouts.
python -B -m strategy_v2.g19_view --browser
"""
import argparse
from base64 import b64encode
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"g19"
TEMPLATE=ROOT/"g19_view.html"
SCRIPTS=(ROOT/"g19_view.py",ROOT/"g19_view_browser.py")
SHAPE=76
TICKS=tuple(range(20,48))
ROLES=("ppo","br2","br3","raid")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as file:
        for chunk in iter(lambda:file.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(f):
    return json.loads(f.read_text("utf-8"))


def cases():
    from strategy_v2.g19_fit import arrays,selected,summary
    p=OUT/"paired.json"
    meta=read(p)
    check(meta["paired"]==sha(OUT/"paired.npz") and meta["setup"]==sha(OUT/"protocol.json")
          and meta["code"]==sha(ROOT/"g19_data.py"),"Data digest")
    d,t=arrays()
    fit=read(OUT/"fit.json")
    name=fit["choice"]
    check(fit["paired"]==sha(p) and fit["study"]==sha(OUT/"study.json"),"Study or sample changed")
    spec=read(OUT/"study.json")
    check(name in spec["methods"] and spec["folds"]==4,"Wrong method")
    for key,h in spec["hashes"].items():
        check(sha(ROOT/(key+".py"))==h,"Estimator changed "+key)
    file=OUT/(name+"_cv.npz")
    prior=read(OUT/(name+"_fit.json"))
    check(prior["cv"]==sha(file) and prior["study"]==fit["study"] and prior["data"]==sha(p),"OOF digest")
    with np.load(file,allow_pickle=False) as z:
        q=z["value"]
    check(q.shape==t["score"].shape and np.isfinite(q).all(),"OOF shape")
    early,later=selected(d,t,q)
    ref=fit["cv"][name]
    check(summary(d,later)==ref["closed"] and summary(d,early)==ref["commit"],"Selection differs")
    check(len(later)==meta["n"]==401 and np.unique(d["board"]).size==meta["boards"]==111,"Training archive")
    check(np.all(early//3==later//3),"First action mismatch")
    records=[]
    for i in range(len(later)):
        records.append(dict(id=i+1,board=int(d["board"][i]),side=int(d["side"][i]),
            role=ROLES[int(d["role"][i])],source=int(d["src"][i]),noise=int(d["noise"][i]),
            pre=int(early[i]),cv=int(later[i]),paths=[]))
    proof=dict(paired=sha(p),protocol=meta["setup"],cv=sha(file),fit=sha(OUT/"fit.json"),choice=name,
               totals=ref["closed"],rows=len(later),boards=meta["boards"])
    return d,records,proof,meta


def times(first):
    return sorted(set(TICKS)|set(int(x) for x in first if x>=0))+[401]


def pack(q):
    discs=q[...,4:].reshape(*q.shape[:-1],32,3)[...,:2]
    xy=np.concatenate((q[...,:4],discs.reshape(*q.shape[:-1],64)),axis=-1)
    check(np.isfinite(xy).all() and np.abs(xy).max()<3.3,"Invalid field coordinates")
    return np.rint(xy*1000.).astype("<i2")


def gather(d,rows,meta,tag,offset):
    """Tick t is the state before issuing command t. Cumulative alerts include the command at t-1."""
    group=np.flatnonzero(d["noise"]==(tag=="noise"))
    n=len(group)
    check(np.array_equal(group,offset+np.arange(n)),"Domain order")
    side=d["side"][group]
    assets={}
    first=np.full((n,9),-1,int)
    for key,h in meta["raw"][tag].items():
        path=OUT/"fit"/tag/(key+".npz")
        m=read(path.with_suffix(".json"))
        check((m["raw"],m["setup"],m["tag"],m["key"],m["n"],m["valid"])==
              (sha(path),meta["setup"],tag,key,n,n) and h==m["raw"],"Archive hash "+tag+key)
        if key=="again":
            continue
        j=int(key[0])*3+int(key[1])
        assets[j]=path
        with np.load(path,allow_pickle=False) as z:
            a=z["alerts"][np.arange(n),:,side]
            check(a.shape==(n,401,3) and np.all(np.diff(a,axis=1)>=0) and not a[:,0].any(),"Warning sequence")
            flags=a.any(2)
            first[:,j]=np.where(flags.any(1),flags.argmax(1),-1)
            check(np.array_equal(a[:,-1],d["foul"][group,j]) and np.array_equal(first[:,j]>=0,d["risk"][group,j]),
                  "Wrong warnings")
    check(set(assets)==set(range(9)) and "again" in meta["raw"][tag],"Incomplete branches")
    ticks=[times(a) for a in first]
    width=max(map(len,ticks))
    tick=np.full((n,width),401,int)
    for i,k in enumerate(ticks):
        tick[i,:len(k)]=k
    safe=np.minimum(399,tick)
    b=np.arange(n)[:,None]
    frames=np.zeros((n,9,width,SHAPE),dtype="<i2")
    ref_colors=None
    for j,path in sorted(assets.items()):
        with np.load(path,allow_pickle=False) as z:
            for k in ("board","side","role","src","idx"):
                check(np.array_equal(z[k],d[k][group]),"Identity "+k)
            colors,values=z["colors"],z["values"]
            if ref_colors is None:
                ref_colors=colors,values
            check(np.array_equal(colors,ref_colors[0]) and np.array_equal(values,ref_colors[1]),"Disc identity")
            check(np.isin(colors,[1,2]).all() and np.all(z["route"]==20) and z["valid"].all(),"Wrong color or period")
            cmd=z["cmd"]
            q=z["qpos"]
            alerts=z["alerts"][np.arange(n),:,side]
            final=pack(z["settled_q"])
            live=z["active"]
            check(np.array_equal(q[:,20:41,:4],d["pose"][group,j]) and
                  np.array_equal(cmd[:,20:41],d["cmd"][group,j]),"Paired trace drift")
            score=z["score"][np.arange(n)[:,None],np.stack((side,1-side),1)]
            win=z["winner"]
            when=z["gold_time"]
            check(np.array_equal(d["gold_time"][group,j],when) and
                  np.array_equal(win==side,d["win"][group,j]) and np.array_equal(win<0,d["tie"][group,j]),"Verdict")
            check(np.array_equal((score[:,0]>0)&(score[:,1]==0),win==side),"First goal")
            active=(tick<400)&live[b,safe]
            f=frames[:,j]
            f[:,:,0]=active
            f[:,:,1:69]=np.where(active[:,:,None],pack(q[b,safe]),final[:,None])
            f[:,:,69:73]=np.where(active[:,:,None],np.rint(1000.*cmd[b,safe].reshape(n,width,4)),0)
            f[:,:,73:76]=alerts[b,np.minimum(tick,400)]
            options=z["action"]
            changed=np.stack([((z["native"][:,r]!=cmd[:,start:start+4,0]).any(2)&live[:,start:start+4]).sum(1)
                              for r,start in enumerate((24,32))],1)
            check(np.array_equal(options,d["act"][group,j]) and np.array_equal(changed,d["executed"][group,j]),"Actual actions")
            if j==0:
                base_cmd=cmd
                base_live=live
            for i,rowid in enumerate(group):
                row=rows[rowid]
                if not j:
                    row.update(ticks=ticks[i],colors=colors[i].tolist(),values=values[i].tolist())
                common=live[i]&base_live[i]
                def divergence(who):
                    pts=np.flatnonzero((cmd[i,:,who]!=base_cmd[i,:,who]).any(1)&common)
                    return int(pts[0]) if len(pts) else -1
                first_tick=int(first[i,j])
                status=0 if win[i]==side[i] else 1 if win[i]>=0 else 2 if when[i]>0 else 3
                row["paths"].append(dict(result=status,secs=round(float(when[i]) or 60.,3),pts=score[i].tolist(),
                    first=first_tick,hit=alerts[i,first_tick].tolist() if first_tick>=0 else [0,0,0],
                    count=alerts[i,-1].tolist(),act=options[i].tolist(),move=changed[i].tolist(),
                    live=[bool(live[i,t]) for t in (24,32)],ours=divergence(0),theirs=divergence(1)))
    result=[]
    for i,seq in enumerate(ticks):
        stop=seq.index(24)
        check(np.all(frames[i,:,:stop]==frames[i,:1,:stop]) and
              np.all(frames[i,:,stop,:69]==frames[i,:1,stop,:69]),"Unshared early history")
        for k in range(0,9,3):
            end=seq.index(32)
            check(np.all(frames[i,k:k+3,:end]==frames[i,k:k+1,:end]) and
                  np.all(frames[i,k:k+3,end,:69]==frames[i,k:k+1,end,:69]),"Unshared second history")
        result.append(frames[i,:,:len(seq)].copy())
    return result


def generate():
    d,rows,proof,meta=cases()
    frames=[]
    for tag in ("fixed","noise"):
        frames.extend(gather(d,rows,meta,tag,len(frames)))
    size=0
    for r,a in zip(rows,frames):
        r["offset"]=size
        size+=a.size
        check(len(r["paths"])==9 and len(r["ticks"])==a.shape[1],"Wrong record")
    buf=b"".join(x.tobytes() for x in frames)
    binary=b64encode(gzip.compress(buf,compresslevel=5,mtime=0)).decode("ascii")
    payload=dict(choice=proof["choice"],rows=rows,cols=SHAPE,size=size,frames=binary)
    text=TEMPLATE.read_text("utf8")
    check(text.count("__PAYLOAD__")==1,"Template")
    html=text.replace("__PAYLOAD__",json.dumps(payload,allow_nan=False,separators=(",",":"))).encode("utf8")
    proof.update(template=sha(TEMPLATE),sources={s.name:sha(s) for s in SCRIPTS},
                 file=hashlib.sha256(html).hexdigest(),bytes=len(html),sample_frames=int(size//SHAPE),
                 frame_bytes_sha256=hashlib.sha256(buf).hexdigest())
    return html,proof


def browser(folder):
    exe=os.environ.get("G19_BROWSER_PYTHON") or shutil.which("python") or sys.executable
    subprocess.run([exe,"-B",str(SCRIPTS[1]),str(folder)],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",
                   OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONUTF8="1"))


if __name__=="__main__":
    from tempfile import TemporaryDirectory
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser",action="store_true")
    p.add_argument("--preview",action="store_true",help="Build and check in temporary folder without publication")
    a=p.parse_args()
    html,proof=generate()
    print(proof,flush=True)
    with TemporaryDirectory() as temp:
        root=Path(temp)
        (root/"review.html").write_bytes(html)
        (root/"view.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2),"utf8")
        if a.browser or a.preview:
            browser(root)
        if not a.preview:
            for name in ("review.html","view.json"):
                src=root/name
                dst=OUT/name
                if dst.exists():
                    check(sha(dst)==sha(src),"Existing file differs "+name)
                else:
                    with dst.open("xb") as f:
                        f.write(src.read_bytes())
