"""Post-hoc robustness checks. No controller selection or training."""
import numpy as np
from pathlib import Path
from strategy_v2.lanes_report import check,OUT,read,digest,save,join,estimate,ROSTER

def study(d,mask):
    ok=d['valid'].all(1)&mask
    near=d["near"]
    touch=d["contact"]
    base=d["win"][:,3].astype(float)
    other=d["win"][:,6].astype(float)
    a=d["win"][:,5].astype(float)
    b=d["win"][:,4].astype(float)
    alter=(d["turn"][:,5,:,8]!=d["turn"][:,5,:,9]).any(1)
    command=d["choice"][:,5]>0
    modified=command.any(1)
    dx=d["edge"]
    flags=d["alert"]
    def summary(scope):
        m=ok&scope
        return dict(n=int(m.sum()),replan=int(base[m].sum()),window=int(b[m].sum()),guided=int(a[m].sum()),
                 replay=int(other[m].sum()),prevented=int((m&flags[:,3]&~flags[:,5]).sum()),
                 new=int((m&~flags[:,3]&flags[:,5]).sum()),gain=int(((a>b)&m).sum()),lost=int(((a<b)&m).sum()))
    obj=dict(all=summary(mask),flank=summary(alter),no_flank=summary(~alter),
             guided_braked=summary(modified),untouched=summary(~modified&~alter))
    calcs=dict(n=ok,total=mask,flank_fixed=ok*alter*(a-b),steer_fixed=ok*(alter|modified)*(a-(base+other)*.5))
    for k in (2,5,15,30,60):
        hit=(dx.min(2)<=k*.001).astype(float)
        calcs["gap_"+str(k)]=ok*(hit[:,5]-(hit[:,3]+hit[:,6])*.5)
    for name,side in (("red",0),("white",1)):obj[name]=summary(d["side"]==side)
    obj.update(paired=estimate(d["board"],calcs),nmodified=int(command[ok].sum()),
       exposure_ms=float(150*command[ok].mean(0).sum()),max_active_ticks=int(command[ok].sum(1).max()))
    return obj
def run():
    report=read(OUT/"audit.json")
    parts=[]
    for k in ("fast","var"):
        d,z=check(k,False)
        assert all(report[k]["meta"][key]==v for key,v in z.items())
        for a in ("cmd","in2","prior2","local","sequence","paths","weight","x"):del d[a]
        parts.append(d)
    d=join(*parts)
    ext=d["role"]<8
    out=dict(archive=digest(OUT/"audit.json"),source=digest(Path(__file__)))
    for k,v in (("external",ext),("original",ext&d["eligible"]),("selfplay",~ext)):
        s=study(d,v)
        obj=report["all"][k]
        assert s["all"]["n"]==obj["n"] and s["all"]["guided"]==obj["plans"]["guided"]["win"]
        assert s["flank"]["n"]==obj["any_flip"]
        assert s["paired"]["gap_2"]==obj["paired"]["guided_contact"]
        out[k]=s
    save(OUT/"residual.json",out)
    print(out["external"]["all"],out["external"]["flank"])
if __name__=="__main__":run()
