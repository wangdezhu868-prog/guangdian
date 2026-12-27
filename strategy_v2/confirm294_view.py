"""Feedback analysis and local replay, with same-parent physical and command comparisons."""
from collections import Counter
import json,sys
import numpy as np
from strategy_v2.confirm294_eval import configure,trial,choose
from strategy_v2.reserve_protocol import ROSTER,ROOT,digest,read,save
from strategy_v2.reserve_view import encode
from strategy_v2.pulse_data import join
from strategy_v2.watch_metric import auc

def feedback(d,z):
    side=d["side"];n=len(side);r=np.arange(n)
    path=z["greedy"];a,b=divmod(path,3)
    out=dict(path=path,clean=d["valid"].all(1),board=d["board"],role=d["role"],side=side,
             delta=d["win"][r,path].astype(int)-d["win"][:,0].astype(int),probe=d["first_act"]==1)
    for late,k,option in ((False,"mid_",a),(True,"late_",b)):
        row=3*r+a if late else r
        base=3*a if late else np.zeros(n,int)
        alt=path if late else a
        pair=z[k+"pair_label"][row,option,1]
        orig=pair//5;now=pair%5
        active=option>0
        mm=d["mm" if late else "mid_mm"][:,:,4,:4].astype(float).reshape(n,-1,2,2)
        x=mm[r,base,1-side];y=mm[r,alt,1-side]
        def gate(pos):
            return np.where(side==0,pos[:,0]>=2600,pos[:,0]<=400)&(abs(pos[:,1]-1000)<=300)
        left=gate(x)&~gate(y)
        back=gate(y)&~gate(x)
        diff=np.linalg.norm(y-x,axis=1)
        assert not ((~active)&((orig!=now)|left|back|(diff>0))).any()
        for name,value in dict(change=z[k+"change"][row,option,1],turn=orig!=now,depart=left,returned=back,
             dist=diff,acted=active,orig=orig,now=now,drivenhome=(orig!=1)&(now==1),
             pressure=(orig!=2)&(now==2),near=gate(x),legal=d["ready"][r,base] if late else d["mid_ready"][:,0]).items():
            out[k+name]=value
    for k in ("turn","depart","returned","acted","drivenhome","pressure"):
        out[k]=out["mid_"+k]|out["late_"+k]
    return out

def summarize(table):
    z=table
    ext=z["clean"]&(z["role"]<8)
    def stats(mask):
        q=ext&mask
        return dict(n=int(q.sum()),plus=int((z["delta"][q]>0).sum()),minus=int((z["delta"][q]<0).sum()))
    out={k:stats(z[k]) for k in ("turn","depart","returned","acted","drivenhome","pressure")}
    out["stable"]=stats(z["acted"]&~z["turn"])
    for prefix in ("mid_","late_"):
        f={k[len(prefix):]:v for k,v in table.items() if k.startswith(prefix)}
        mask=ext&f["acted"]
        changed=f["turn"][mask]
        confidence=f["change"][mask]
        values=dict(n=int(mask.sum()),true=int(changed.sum()),expected=float(confidence.sum()),
                    n_depart=int(f["depart"][mask].sum()),n_return=int(f["returned"][mask].sum()),
                    near=int(f["near"][mask].sum()),dist150=int((f["dist"][mask]>=150.).sum()),
                    turn_without150=int((changed&(f["dist"][mask]<150.)).sum()),
                    displacement_without_turn=int((~changed&(f["dist"][mask]>=150.)).sum()),
                    matrix=np.bincount((f["orig"]*5+f["now"])[mask],minlength=25).reshape(5,5).tolist())
        if changed.any() and not changed.all():values["auc"]=float(auc(confidence,changed))
        out[prefix[:-1]]=values
    return out

def with_choices(d,z,tag,fx):
    # Use the same trajectory encoder as the parent. A 105-only decision is the first-only comparator.
    view=dict(z,reserve=z["greedy"],tree=z["reserve"],commit=z["firstonly"],midval=z["greedy_q"],
              lateval=z["greedy_late"],request=z["firstonly"])
    from strategy_v2.confirm294_cal import CAL,apply
    params=read(CAL)
    def calibrated(k):
        net=z[k+"_change"][:,1:,1];tree=z[k+"_tree"][:,15:17]
        out=apply(params["models"][k],net,tree)
        return np.rint(1000*out).astype(int).reshape(len(fx["clean"]),-1,2)
    probabilities=np.concatenate([calibrated("mid"),calibrated("late")],axis=1)
    rows=encode(d,view,tag)
    for i,v in zip(np.flatnonzero(fx["clean"]),rows,strict=True):
        assert v["plan"]==int(fx["path"][i]) and v["id"]==int(fx["board"][i])
        v["cal"]=probabilities[i].tolist()
        for k in ("turn","depart","returned","probe"):v[k]=bool(fx[k][i])
    return rows

def main(smoke=False):
    out=trial.OUT
    if not smoke:
        configure()
        report=read(out/"report.json")
        assert report["protocol"]==digest(trial.LOCK)
    else:
        out=ROOT.parent/"tmp/greedy_smoke"
        out.mkdir(exist_ok=True)
        report=read(trial.old.OUT/"report.json")
    entries=[];frames=[]
    for tag in (("fixed",) if smoke else ("fixed","noise")):
        src=(trial.old.OUT if smoke else out)/tag
        d,proof=trial.data.checked(tag)
        assert digest(src/"decisions.npz")==report[tag]["decisions"] and proof["sample"]==report[tag]["proof"]["sample"]
        with np.load(src/"decisions.npz",allow_pickle=False) as h:z=dict(h)
        ids,q,w=choose(trial.data.batch(d),trial.data.batch(d,True))
        if smoke:z.update(greedy=ids,firstonly=3*(ids//3),greedy_q=q,greedy_late=w)
        assert np.array_equal(ids,z["greedy"]) and np.array_equal(q,z["greedy_q"]) and np.array_equal(w,z["greedy_late"])
        fx=feedback(d,z)
        entries.extend(with_choices(d,z,tag,fx))
        frames.append(fx)
        del d,z
    t=join(frames)
    table=summarize(t)
    count=table["acted"]
    if not smoke:
        paired=report["paired"];m=paired["primary"]
        assert len(entries)==paired["external"]["n"]+paired["internal"]["n"]
        other=paired["external"]["change"]["greedy_selective"]
        assert all(count[k]==other[k] for k in count)
        header=dict(roles=ROSTER,n=m["n"],a=m["plans"]["selective"]["win"],b=m["plans"]["greedy"]["win"],
                    effect=m["effect"]["greedy_selective_win"],counts=count)
    else:header=dict(roles=ROSTER,n=0,a=0,b=0,effect=dict(pp=0,ci=[0,0]),counts=count)
    f=out/"feedback.npz"
    np.savez_compressed(f,**t)
    save(out/"feedback.json",dict(data=digest(f),source=digest(ROOT/"confirm294_view.py"),**table))
    tpl=ROOT/"confirm294_review.html"
    page=tpl.read_text("utf8").replace("@@S@@",json.dumps(header)).replace("@@ENTRIES@@",json.dumps(entries,separators=(",",":")))
    target=out/"review.html"
    target.write_text(page,"utf8")
    save(out/"review.json",dict(cases=len(entries),sha=digest(target),template=digest(tpl),
         report=None if smoke else digest(out/"report.json"),feedback=digest(out/"feedback.json")))
    print(len(entries),count,table["turn"],table["depart"],table["returned"])
if __name__=="__main__":
    assert sys.argv[1:] in ([],["--smoke"])
    main(bool(sys.argv[1:]))
