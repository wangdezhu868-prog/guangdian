"""One full 120 s replay for every valid read-versus-whole pair. Store common prefix once per board side and role."""
from pathlib import Path
from hashlib import sha256
import base64,json,gzip,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/reply294"
NAMES=["whole","reply","commit","mid_reply","late_reply","network","direct","blind","trees","greedy_net","pooled","selective","repeat"]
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
    d,p,z=[table(base,k,record) for k in ("outcomes","choices","output")]
    game=read(base/"manifest.json")
    assert record["proof"]["sample"]==game["sha"]
    assert game["sha"]==digest(base/"data.npz")
    with np.load(base/"data.npz",allow_pickle=False) as f:
        layout=f["start"];colors=f["color"];values=f["value"]
        block={k:f[k] for k in ("first_mm","mid_mm","mm","mid_ready")}
        block["float32"]=(f["stop"],f["final"])
        block["final"]=np.rint(block["float32"][1]*1000.).astype(np.int16).reshape(len(layout),10,64)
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
        frames=[pre[None],block['first_mm'][i]]
        routes=[];edges=[]
        for idx in ids:
            leaf=idx
            mid=leaf//3 if leaf!=9 else 0
            last=block["mm"][i,leaf]
            final=np.r_[last[-1,:4],block["final"][i,leaf]]
            frames.extend([block["mid_mm"][i,mid],last,final[None]])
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
            def at(t):return z[name+"_"+t][i]
            pair=at("pair")[:,1]
            truth=np.r_[pair[0]//5,pair%5]
            alt=at("joint")[:,1].reshape(2,5,5).sum(1)
            pred=np.vstack((at("original")[1],alt))
            actual=np.rint(at("loc")[:,0]*1000.).astype(int)
            gate=(actual[:,0]>2600)&(abs(actual[:,1])<300)
            error=np.linalg.norm(at("prior")[:2]-at("now_at"))
            prev=at("previous")
            ready=bool(d["fresh"][i] if name=="late" else block["mid_ready"][i,0])
            return dict(pred=unit(pred),turn=unit(at("turn")[:,1]),prior=unit(prev),prior_truth=int(at("prev")),
                residual=round(error*1000),actual=array(actual[:,0]-actual[0,0]),toward=unit(at("effect")[:,0,2]),
                far=unit(at("displaced")[:,0]),act=int(action),truth=array(truth),gate=array(gate),
                q=unit(at("q")),ready=ready,valid=bool(at("eligible")))
        a,b=divmod(selected,3)
        early=advisory("mid",a);late=advisory("late",b)
        assert a==int(z["mid_chosen"][i]) and b==int(z["late_chosen"][i])
        revised=bool(b!=p["commit"][i]%3 and paths[2]>=0)
        commit_diff=int(d["win"][i,selected])-int(d["win"][i,p["commit"][i]])
        turned=any(t["act"] and t["truth"][t["act"]]!=t["truth"][0] for t in (early,late))
        departed=any(t["act"] and t["gate"][0] and not t["gate"][t["act"]] for t in (early,late))
        extra=dict(first=int(d["first"][i]),skill=int(d["first_option"][i]),gold=int(d["gold"][i]),
            colors=array(colors[i]),values=array(values[i]),paths=paths,routes=routes,edges=edges,mid=early,late=late,plan=int(z['opening'][i]))
        frame=np.concatenate(frames,axis=0)
        assert frame.shape==(6+len(ids)*26,68)
        delta=np.diff(frame,axis=0,prepend=np.zeros_like(frame[:1])).astype("<i2")
        assert np.array_equal(delta.cumsum(0),frame)
        payload=json.dumps(extra,separators=(",",":"),allow_nan=False).encode()+b"\n"+delta.tobytes()
        delta=int(d["win"][i,selected])-int(d["win"][i,paths[0]])
        rival=int(d["role"][i])
        rows.append(dict(seed=int(d["board"][i]),side=int(d["side"][i]),r=rival,
           delta=delta,dr=tag=="noise",turn=turned,leave=departed,probe=extra["first"]==1,
           active=bool(selected!=paths[0]),coast=bool(d["coast"][i,selected] or d["coast"][i,paths[0]]),
           stop=bool(d["reversed"][i,selected] or d["reversed"][i,paths[0]]),
           rethink=revised,rescue=revised and commit_diff>0,regret=revised and commit_diff<0,alert=bool(d["alert"][i,selected] and not d["alert"][i,paths[0]]),code=base64.b64encode(gzip.compress(payload,compresslevel=2,mtime=0)).decode()))
    assert nvalid==[record["stats"][t]["n"] for t in ("primary","family")]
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
    s=report["stats"]
    e=s["primary"]
    assert sum(r["r"]<8 for r in allrows)==e["n"]
    assert sum(r["delta"] for r in allrows if r["r"]<8)==e["effects"]["reply_whole_win"]["net"]
    head=dict(roles=read(OUT/"protocol.json")["roles"],keys=NAMES,n=e["n"],
        a=e["plans"]["whole"]["win"],b=e["plans"]["reply"]["win"],effect=e["effects"]["reply_whole_win"],
        family=s["family"]["n"],selected=e["changes"]["reply_whole"])
    page=ROOT/"reply294_review.html"
    raw=page.read_text("utf8").replace("%%DATA%%",json.dumps(allrows,separators=(",",":"))).replace("%%META%%",json.dumps(head))
    dst=OUT if final else ROOT.parent/"tmp/reply_preview"
    dst.mkdir(exist_ok=True)
    f=dst/"review.html"
    f.write_text(raw,"utf8")
    rec=dict(file=digest(f),size=f.stat().st_size,template=digest(page),source=digest(Path(__file__)),games=len(allrows),results=digest(src))
    write(dst/"review.json",rec)
    print(rec)
if __name__=="__main__":
    tag=sys.argv[1]
    if tag in ("fixed","noise"):encode(tag)
    elif tag=="preview":build(["fixed"])
    elif tag=="final":build(["fixed","noise"])
    else:raise ValueError(tag)
