"""All healthy decision trees, compressed independently for local, on-demand replay."""
import base64,gzip,json,sys
import numpy as np
from strategy_v2.reserve_study import inputs
from strategy_v2.reserve_data import in_goal
from strategy_v2.reserve_protocol import ROSTER,ROOT,OUT,digest,read,save
def bitmap(mask):
    return np.packbits(mask,axis=-1,bitorder="little").copy().view("<u4")[...,0]
def encode(d,z,tag,limit=None):
    out=[]
    clean=d["valid"].all(1)
    c=d["color"]
    s=d["side"]
    own=c==(1+s[:,None])
    goal=in_goal(d["mid_position"][:,0],c)
    final=in_goal(d["final"],c[:,None])
    atstop=in_goal(d["stop"],c[:,None])
    end=bitmap(final)
    begin=bitmap(goal)
    stop=bitmap(atstop)
    index=np.arange(len(s))
    elapsed=(d["settled"]*5-120000).astype(int)
    vel=np.rint(np.linalg.norm(d["velocity"],axis=3)*1000.).astype(int)
    plans=z["reserve"]
    chosen=d["win"][index,plans]
    eligible=np.flatnonzero(clean)
    if limit:eligible=eligible[:limit]
    for i in eligible:
        y=int(plans[i])
        first=d["first_mm"][i]
        pos=d["mm"][i]
        second=d["mid_mm"][i]
        tail=np.concatenate((pos[:,-1,:4],np.round(1000*d["final"][i]).reshape(10,64)),1)
        last=np.concatenate((pos,tail[:,None]),1)
        arrays=np.concatenate((d["start"][i,None],first,second.reshape(-1,68),last.reshape(-1,68)),0)
        assert arrays.shape==(196,68) and np.isfinite(arrays).all()
        delta=np.diff(arrays,axis=0,prepend=np.zeros_like(arrays[:1])).astype("<i2")
        assert (delta.cumsum(0)==arrays).all()
        # Full joint models stored separately. Viewer displays 3s marginal for each first action.
        f=z["mid_pair"][i,:,1].reshape(3,5,5).sum(-2)
        g=z["late_pair"][3*i:3*i+3,:,1].reshape(3,3,5,5).sum(-2)
        def rounded(a):return np.rint(a*1000).astype(int).tolist()
        early=np.asarray([d["first_option"][i],d["mid_ready"][i,0],d["first_act"][i]],int)
        extra=dict(colors=c[i].tolist(),values=d["value"][i].tolist(),begin=int(begin[i]),end=end[i].tolist(),stop=stop[i].tolist(),
             decision=early.tolist(),fresh=d["ready"][i,::3][:3].astype(int).tolist(),clock=elapsed[i].tolist(),
             status=d["score"][i].astype(int).tolist(),stopped=d["at_stop"][i].astype(int).tolist(),warning=d["alert"][i].astype(int).tolist(),
             estimate=rounded(z["midval"][i]),updated=rounded(z["lateval"][3*i:3*i+3]),tentative=int(z["request"][i]),
             mf=rounded(f),lf=rounded(g),mc=rounded(z["mid_change"][i,:,1]),lc=rounded(z["late_change"][3*i:3*i+3,:,1]),
             ma=(z["mid_pair_label"][i,:,1]%5).tolist(),la=(z["late_pair_label"][3*i:3*i+3,:,1]%5).tolist(),
             speed=vel[i].tolist(),gain=int(z["tree"][i]),prior=int(z["relay"][i]),reg=d["regular"][i].tolist(),
             before=d["mid_info"][i,0,2:4].astype(int).tolist(),after=d["info"][i,[0,3,6],2:4].astype(int).tolist())
        raw=delta.tobytes()+json.dumps(extra,separators=(",",":"),allow_nan=False).encode()
        encoded=base64.b64encode(gzip.compress(raw,compresslevel=3,mtime=0)).decode()
        delta_win=int(chosen[i])-int(d["win"][i,0])
        q=next((a for a in [y,0,*range(1,9)] if (d["at_stop"][i,a]!=d["score"][i,a]).any()),-1)
        lost=bool((goal[i]&own[i]&final[i,0]&~final[i,y]).any())
        freed=bool((~goal[i]&own[i]&~final[i,0]&final[i,y]).any())
        out.append(dict(id=int(d["board"][i]),r=int(d["role"][i]),side=int(s[i]),gold=int(d["gold"][i]),domain=tag,
           plan=y,commit=int(z["commit"][i]),delta=delta_win,coast=q,lost=lost,added=freed,repeat=bool((d["score"][i,0]!=d["score"][i,9]).any()),payload=encoded))
    return out
def build():
    report=read(OUT/"report.json")
    entries=[]
    for tag in ["fixed","noise"]:
        d,z=inputs(tag,report)
        entries.extend(encode(d,z,tag))
        del d,z
    s=report["paired"]
    assert len(entries)==s["external"]["n"]+s["internal"]["n"]
    counts=s["external"]["change"]["reserve_selective"]
    assert [sum(e["delta"]==k and e["r"]<8 for e in entries) for k in [1,-1]]==[counts["plus"],counts["minus"]]
    m=s["primary"]
    header=dict(roles=ROSTER,n=m["n"],a=m["plans"]["selective"]["win"],b=m["plans"]["reserve"]["win"],
       effect=m["effect"]["reserve_selective_win"],counts=counts)
    return write(entries,header,OUT)
def write(entries,header,out):
    tpl=ROOT/"reserve_review.html"
    f=out/"review.html"
    html=tpl.read_text("utf8").replace("@@S@@",json.dumps(header)).replace("@@ENTRIES@@",json.dumps(entries,separators=(",",":")))
    f.write_text(html,"utf8")
    stats=dict(cases=len(entries),size=f.stat().st_size,sha=digest(f),source=digest(tpl),code=digest(ROOT/"reserve_view.py"),
        report=digest(OUT/"report.json") if out==OUT else None)
    save(out/"review.json",stats)
    print(stats)
if __name__=="__main__":build()
