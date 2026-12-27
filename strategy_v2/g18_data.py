"""Derive paired G11 first opportunities only. All observations are cut before issuing the action."""
from pathlib import Path
import csv
import json
import numpy as np
from strategy_v2.g18_live import ROOT,OUT,sha,read,check,features,Camera,HORIZONS,WIDTH

SOURCES=("g16","g17","stable294_gold")
TAGS=("main_A","main_B","random_A","random_B")
KEEP=("ppo","br2","br3","raid")
RAW=("winner","valid","foul_counts","active","cmd","local","tracks","state")


def put(path,data):
    b=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False).encode("utf8")
    if path.exists():
        check(path.read_bytes()==b,"Existing result differs "+str(path))
    else:
        with path.open("xb") as f:
            f.write(b)


def join(parts):
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}


def labels(c,active,side,first):
    n=len(first)
    res=[]
    for delta in HORIZONS:
        i=np.arange(n)
        live=active[i,first+delta]
        cmd=c[i,first+delta,1]
        x=cmd[:,0]*(1-2*side)
        y=cmd[:,1]
        d=np.where(~live,5,np.where(x*x+y*y<.01,0,np.where(abs(x)>=abs(y),np.where(x<0,1,2),np.where(y<0,3,4))))
        res.append(d)
    return np.column_stack(res)


def outcomes(a,b,side,first,offset):
    idx=np.arange(len(side))
    wins=np.stack([z["winner"]==side for z in (a,b)],1)
    risk=np.stack([(z["foul_counts"][idx,side]>0).any(1) for z in (a,b)],1)
    dd=wins[:,1].astype(int)-wins[:,0]
    rr=risk[:,1].astype(int)-risk[:,0]
    outcome=np.column_stack((dd,rr,dd>0,dd<0,rr>0,rr<0))
    dirs=[labels(z["cmd"],z["active"],side,first-offset) for z in (a,b)]
    live=(dirs[0]!=5)&(dirs[1]!=5)
    mind=np.concatenate([np.eye(6)[k] for k in dirs]+[live[:,:,None],(live&(dirs[0]!=dirs[1]))[:,:,None]],2)
    return dict(reaction=mind.reshape(len(side),-1).astype(np.float32),outcome=outcome.astype(np.float32),
                wins=wins.astype(np.int8),flags=risk.astype(np.int8))


def encode(a,b,side,first,offset,cam):
    rows=[]
    accepted=np.zeros(len(side),bool)
    timing=np.zeros(len(side),int)
    for j,t in enumerate((20,24)):
        k=t-offset
        h=slice(j*4,j*4+6)
        x,m,offered,fast=features(cam,t,a["local"][:,h],a["tracks"][:,h],a["cmd"][:,k-5:k,0],
                                 side,a["state"][:,j],a["active"][:,k])
        offered&=~accepted
        timing[offered]=t
        if offered.any():
            w=offered
            check(np.array_equal(a["cmd"][w,:k],b["cmd"][w,:k]),"Pre-intervention drift")
            check(np.array_equal(a["cmd"][w,k,1],b["cmd"][w,k,1]),"Contemporaneous opponent drift")
            for name in ("local","tracks"):
                check(np.array_equal(a[name][w,h],b[name][w,h]),"Different camera prefix")
        accepted|=offered
        rows.append((x,m))
    check(np.array_equal(timing,first),"Source mismatches G11")
    chosen=[np.where((first==24)[:,None],rows[1][j],rows[0][j]) for j in range(2)]
    return dict(current=chosen[0],motion=chosen[1])


def historical(source,cam):
    root=OUT.parent/source
    stamp=read(root/"verified.json")["files"]
    check(all(sha(root/k)==h for k,h in stamp.items()),"Archived source "+source)
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        metadata=list(csv.DictReader(f))
    records=[]
    sizes={}
    for j,tag in enumerate(TAGS if source!="stable294_gold" else ("fixed","noise")):
        if source!="stable294_gold":
            rows=metadata[j*480:(j+1)*480]
            keep=np.array([r["opponent"] in KEEP for r in rows])
            check(np.array_equal(keep,np.arange(480)<384),"Five-role order")
            if source=="g16":
                arm=np.array([{"ppo":0,"race":2,"late":3}[r["vision_arm"]] for r in rows])
                first=np.array([0,0,20,24])[arm]
            else:
                arm=np.full(480,2)
                first=np.array([0,0,20,24])[[int(r["route"]) for r in rows]]
            offset=12
            with np.load(root/(tag+".npz"),allow_pickle=False) as z:
                side=z["side"]
                board=z["board"]
                a,b={},{}
                for name in RAW:
                    v=z[name]
                    if name in ("local","tracks"):
                        v=v[:,:,3:13]
                    a[name]=v[0]
                    b[name]=v[arm,np.arange(480)]
            check(all(int(r["included"]) for r in rows),"Rejected source board")
        else:
            rows=metadata[j*1536:(j+1)*1536]
            keep=np.array([r["role"] in KEEP for r in rows])
            check(np.array_equal(keep,np.isin(np.arange(1536)//192,[1,2,3,4])),"Eight-role order")
            expected=read(root/"report.json")["archive"][tag]
            a,b={},{}
            offset=0
            for branch,data in (("ppo",a),("vision",b)):
                path=root/(tag+"_"+branch+".npz")
                check(sha(path)==expected[branch]["raw"],"Old paired archive")
                with np.load(path,allow_pickle=False) as z:
                    data.update({k:z[k] for k in RAW})
                    side=z["side"]
                    board=z["board"]
                    if branch=="vision":
                        first=z["route"]
            check(np.array_equal(first,[int(r["route"]) for r in rows]),"Archived timing")
        check(np.array_equal(board,[int(r["gold_board" if not offset else "board"]) for r in rows]),"Board identity")
        side,first,board=side[keep],first[keep],board[keep]
        a,b=[{k:v[keep] for k,v in z.items()} for z in (a,b)]
        check(a["valid"].all() and b["valid"].all(),"Health")
        features_=encode(a,b,side,first,offset,cam)
        # Non-opportunities never train an action effect. Their endpoints match and they remain in all-start denominators.
        y=outcomes(a,b,side,np.where(first>0,first,20),offset)
        check(not y["outcome"][first==0].any(),"No-op outcome drift")
        opponents=[KEEP.index(r.get("opponent",r.get("role"))) for r,k in zip(rows,keep) if k]
        block=dict(**features_,**y,board=board,side=side,first=first,op=np.asarray(opponents),
                   source=np.full(len(board),SOURCES.index(source)),noise=np.full(len(board),int(tag in ("noise","random_A","random_B"))))
        records.append(block)
        sizes[tag]=dict(n=len(first),target=int((first>0).sum()),early=int((first==20).sum()))
    return join(records),sizes


def compile_data():
    parts=[]
    groups={}
    cam=Camera(ROOT/"results")
    for s in SOURCES:
        d,groups[s]=historical(s,cam)
        print("archived",s,groups[s],flush=True)
        parts.append(d)
    d=join(parts)
    check(len(d["first"])==4608 and len(set(d["board"]))==288,"Repeated or missing boards")
    return d,groups
