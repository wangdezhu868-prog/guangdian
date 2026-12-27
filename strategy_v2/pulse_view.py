"""Make an offline comparison of measured Mini observation branches. Not a generated motion model."""
from strategy_v2.pulse_data import ROOT,OUT,MODEL,read,digest,save,directions,events
from strategy_v2.pulse_rule import POLICIES
from strategy_v2.pulse_live import Pulse,choices,scores
import numpy as np
import json
def pack(tag,meta):
    f=OUT/tag
    assert meta["manifest"]==digest(f/"manifest.json") and read(f/"manifest.json")["sha"]==digest(f/"data.npz")
    with np.load(f/"data.npz",allow_pickle=False) as z:d=dict(z)
    with np.load(f/"selected.npz",allow_pickle=False) as z:d.update(dict(z))
    picks={k[4:]:d[k] for k in d if k.startswith("pol_")}
    sel=np.flatnonzero((d["role"]<8)&d["valid"].all((1,2))&np.logical_or.reduce([a>0 for k,a in picks.items() if k!="repeat"]))
    net=Pulse(MODEL)
    examples=[]
    roles=read(OUT/"plan.json")["roles"]
    for i in sel:
        def v(k):return d[k][i]
        def r(a):return np.asarray(a).astype(float).round(4).tolist()
        def motion(pre):
            z=v(pre+"local")
            p=z[...,::4,:4].round().astype(int)
            ok=(z[...,::4,2]>=0)&(z[...,::4,6]>=0)&(z[...,::4,6]<.45)
            if v("side"):p[...,[0,2]]=3000-p[...,[0,2]]
            p[...,2:][~ok]=-1
            return p.tolist()
        early=net.decision(v("early_x")[0:1,:131],v("early_stage")[0],v("early_fresh")[0])
        late=[]
        for a in (0,1):
            x=v("early_x")[a:a+1]
            item=net.decision(x,v("stage")[a,0],v("fresh")[a,0])
            cmd=directions(v("cmd")[a:a+1,:3])[0]
            evt=events(v("base")[a:a+1,0,:2],v("path")[a:a+1,:3,:3,:2])[0]
            late.append(dict(pr=r(item["direction"]),gain=r(item["delta_at_102"]),shift=r(item["shift"]),
                   route=r(item["route"]),cmd=cmd.tolist(),event=evt.tolist(),w=round(item["wait_value"],4),
                   p=r(item["behind_tie_ahead"]),ok=bool(v("act")[a,1])))
            for key,p in picks.items():
                if key=="repeat":continue
                t=early["proposals"].get(key,0)
                if t==a:assert p[i]==t*4+item["proposals"][key]
        examples.append(dict(tag=tag,id=int(v("board")),side=int(v("side")),role=roles[v("role")],prior=r(early["behind_tie_ahead"]),
            late=late,ee=motion("early_"),ff=motion(""),first=v("early_act").tolist(),
            seq1=v("early_sequence")[:,::4].tolist(),seq2=v("sequence")[:,:,::4].tolist(),
            before=v("early_base")[0,2:4].astype(int).tolist(),mid=v("base")[:,0,2:4].astype(int).tolist(),
            after=v("score").astype(int).tolist(),win=v("win").astype(int).tolist(),alarm=v("alert").astype(int).tolist(),
            sel={k:int(a[i]) for k,a in picks.items()}))
    return examples

def main():
    report=read(OUT/"report.json")
    data=pack("main",report["main"]["proof"])+pack("noise",report["noise"]["proof"])
    card=report["primary"]
    slim=dict(n=card["n"],old=card["policies"]["old"]["win"],late=card["policies"]["pulse"]["win"],
          advance=card["policies"]["advance"]["win"],ci=card["effect"]["advance_old_win"]["ci"])
    s=(ROOT/"pulse_review.html").read_text("utf8")
    path=OUT/"review.html"
    path.write_text(s.replace("@@SUMMARY@@",json.dumps(slim)).replace("@@DATA@@",json.dumps(data,separators=(",",":"),allow_nan=False)),"utf8")
    rec=dict(view=digest(path),report=digest(OUT/"report.json"),examples=len(data),bytes=path.stat().st_size,
              template=digest(ROOT/"pulse_review.html"),source=digest(ROOT/"pulse_view.py"))
    save(OUT/"review.json",rec)
    print(rec)
if __name__=="__main__":main()
