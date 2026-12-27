"""One full 120 s replay for every valid read-versus-whole pair. Store common prefix once per board side and role."""
from pathlib import Path
from hashlib import sha256
import base64,json,gzip,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/whole294"
NAMES=["read","whole","selective","no_first","last_only","first_mid","first_late","response","independent","forest","blend","repeat"]
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text("utf8"))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(",",":")),"utf8")
def table(root,name,stamp):
    f=root/(name+".npz")
    assert digest(f)==stamp[name]
    with np.load(f,allow_pickle=False) as h:return dict(h)
def encode(tag):
    base=OUT/tag
    record=read(base/"results.json")
    d,p,z=[table(base,k,record) for k in ("outcomes","policies","output")]
    game=read(base/"manifest.json")
    assert record["proof"][0]["sample"]==digest(base/"manifest.json")
    for k,h in game["files"].items():assert digest(base/k)==h
    with np.load(base/"prefix.npz",allow_pickle=False) as f:
        layout=f["prefix"];colors=f["color"];values=f["value"];order=f["allocation"]
    arms=[]
    for j in (0,1):
        with np.load(base/f"pass{j}.npz",allow_pickle=False) as f:
            part={k:f[k] for k in ("first_mm","mid_mm","mm")}
            part["float32"]=(f["stop"],f["final"])
            part["final"]=np.rint(part["float32"][1]*1000.).astype(np.int16).reshape(len(layout),10,64)
            arms.append(part)
    rows=[]
    nvalid=[0,0]
    def array(a):return a.astype(int).tolist()
    def unit(a):return array(np.rint(a*1000.))
    for i,pre in enumerate(layout):
        paths=[int(p[name][i]) if d["valid"][i,p[name][i]] else -1 for name in NAMES]
        if -1 in paths[:2]:continue
        family=int(d["role"][i]>=8)
        nvalid[family]+=1
        selected=paths[1]
        ids=sorted(set(k for k in paths if k>=0))
        frames=[pre]
        routes=[];edges=[]
        for idx in ids:
            root,leaf=divmod(idx,10)
            mid=leaf//3 if leaf!=9 else 0
            block=arms[int(order[0,i]!=root)]
            last=block["mm"][i,leaf]
            final=np.r_[last[-1,:4],block["final"][i,leaf]]
            frames.extend([block["first_mm"][i],block["mid_mm"][i,mid],last,final[None]])
            # Preserve exact float32 metres in the narrow strips where millimetre roundoff can change a score.
            for offset,v in enumerate((last[-1],final)):
                edge=[]
                for i0,c in enumerate(colors[i]):
                    xx,yy=v[4+2*i0:6+2*i0]
                    u=int(xx) if c==1 else 3000-int(xx)
                    if 33<=u<=367 and 733<=yy<=1267 and (u in (33,34,366,367) or yy in (733,734,1266,1267)):
                        edge.append([i0,*block["float32"][offset][i,leaf,i0].tolist()])
                edges.append(edge)
            routes.append([idx,int(d["sequence"][i,idx]),*array(d["at_stop"][i,idx]),*array(d["score"][i,idx]),
                           int(d["win"][i,idx]),int(d["warnings"][i,idx]),int(d["match_warnings"][i,idx])])
        def advisory(name,action):
            q=z["greedy_q"][i] if name=="mid" else z["greedy_end"][3*i+selected//3]
            def at(t):return z[name+"_"+t][i]
            return dict(pred=unit(at("response")),turn=unit(at("shift")),dist=array(np.rint(at("distance"))),
                far=unit(at("displaced")),act=int(action),truth=array(at("direction")),
                actual=array(np.rint(at("delta"))),gate=array(at("home")),q=unit(q),ready=bool(at("ready")))
        a,b=divmod(selected,3)
        early=advisory("mid",a);late=advisory("late",b)
        assert a==int(z["mid_move"][i]) and b==int(z["late_move"][i])
        turned=any(t["act"] and t["truth"][t["act"]]!=t["truth"][0] for t in (early,late))
        departed=any(t["act"] and t["gate"][0] and not t["gate"][t["act"]] for t in (early,late))
        extra=dict(first=int(d["first"][i]),skill=int(d["first_option"][i]),gold=int(d["gold"][i]),
            colors=array(colors[i]),values=array(values[i]),paths=paths,routes=routes,edges=edges,mid=early,late=late)
        frame=np.concatenate(frames,axis=0)
        assert frame.shape==(171+len(ids)*31,68)
        delta=np.diff(frame,axis=0,prepend=np.zeros_like(frame[:1])).astype("<i2")
        assert np.array_equal(delta.cumsum(0),frame)
        payload=json.dumps(extra,separators=(",",":"),allow_nan=False).encode()+b"\n"+delta.tobytes()
        delta=int(d["win"][i,selected])-int(d["win"][i,paths[0]])
        rival=int(d["role"][i])
        rows.append(dict(seed=int(d["board"][i]),side=int(d["side"][i]),r=rival,
           delta=delta,dr=tag=="random",turn=turned,leave=departed,probe=extra["first"]==1,
           active=bool(selected!=paths[0]),coast=bool(d["coast"][i,selected] or d["coast"][i,paths[0]]),
           stop=bool(d["reversed"][i,selected] or d["reversed"][i,paths[0]]),
           rethink=bool(b!=0),code=base64.b64encode(gzip.compress(payload,compresslevel=2,mtime=0)).decode()))
    assert nvalid==[record[t]["n"] for t in ("external","family")]
    dst=base/"rows.json"
    write(dst,rows)
    write(base/"rows_meta.json",dict(source=digest(Path(__file__)),data=digest(dst),results=digest(base/"results.json"),n=nvalid))
    print(tag,nvalid,dst.stat().st_size)
def build(tags):
    allrows=[]
    for tag in tags:
        meta=read(OUT/tag/"rows_meta.json")
        assert meta["source"]==digest(Path(__file__)) and meta["data"]==digest(OUT/tag/"rows.json")
        assert meta["results"]==digest(OUT/tag/"results.json")
        allrows.extend(read(OUT/tag/"rows.json"))
    final=len(tags)==2
    src=OUT/"report.json" if final else OUT/tags[0]/"results.json"
    report=read(src)
    s=report["paired"] if final else report
    e=s["external"]
    assert sum(r["r"]<8 for r in allrows)==e["n"]
    assert sum(r["delta"] for r in allrows if r["r"]<8)==e["effects"]["whole_read_win"]["net"]
    head=dict(roles=read(OUT/"protocol.json")["roles"],keys=NAMES,n=e["n"],
        a=e["plans"]["read"]["win"],b=e["plans"]["whole"]["win"],effect=e["effects"]["whole_read_win"],
        family=s["family"]["n"],selected=e["changes"]["whole_read"])
    page=ROOT/"whole294_review.html"
    raw=page.read_text("utf8").replace("%%DATA%%",json.dumps(allrows,separators=(",",":"))).replace("%%META%%",json.dumps(head))
    dst=OUT if final else ROOT.parent/"tmp/whole_preview"
    dst.mkdir(exist_ok=True)
    f=dst/"review.html"
    f.write_text(raw,"utf8")
    rec=dict(file=digest(f),size=f.stat().st_size,template=digest(page),source=digest(Path(__file__)),games=len(allrows),results=digest(src))
    write(dst/"review.json",rec)
    print(rec)
if __name__=="__main__":
    tag=sys.argv[1]
    if tag in ("standard","random"):encode(tag)
    elif tag=="preview":build(["standard"])
    elif tag=="final":build(["standard","random"])
    else:raise ValueError(tag)
