"""One advisory session per gold match, never commands motors. No hidden features."""
from strategy_v2.g20_live import Player,OUT,ACT,TIMES,read
import argparse,json
from pathlib import Path
import numpy as np
def finite(a,shape):
    x=np.asarray(a,dtype="f")
    if not np.isfinite(x).all() or x.shape!=shape:raise ValueError("data shape or units")
    return x.copy()
def pointer_record(p,tracks):
    index=int(np.argmax(p))
    classes=("unmatched","no_active_target","ended")
    out=dict(top=index,category=classes[index-32] if index>=32 else "local_track",mass=float(p[index]),
          probability=p.tolist())
    if index<32:
        x,y,team,value,age,confidence=tracks[index]
        out["observation"]=dict(x_mm=float(x),y_mm=float(y),team=int(team),value=float(value),age_s=float(age),confidence=float(confidence))
    return out

class Session:
    def __init__(self):
        self.model=Player()
        self.reset()
    def reset(self):
        self.key=None
        self.next=24
        self.previous=0
        self.initial=None
    def feed(self,f):
        tick=self.next
        self.next=None
        if tick is None or type(f["tick"])!=int or tick!=f["tick"]:raise ValueError("closed or wrong tick")
        m,c,s=f["match"],f["clock"],f["side"]
        if type(s)!=int or s not in (0,1) or not all(isinstance(v,str) and v for v in (m,c)):raise ValueError("stream")
        if self.key is not None and self.key!=(m,c,s):raise ValueError("changed stream")
        if type(f["active"])!=bool:raise ValueError("active flag")
        if not f["active"]:return dict(tick=tick,status="ended",executed=False,next=None)
        if type(f["asof"])!=int or f["asof"]!=tick:raise ValueError("late observation")
        times=np.asarray(f["ticks"])
        if times.dtype.kind not in ("i","u") or not np.array_equal(times,np.arange(tick-5,tick+1)):raise ValueError("missing observation")
        if tick==32 and (type(f.get("confirmed"))!=int or f["confirmed"]!=self.previous):raise ValueError("unconfirmed first option")
        a=finite(f["local"],(6,28));u=finite(f["own"],(5,2));tr=finite(f["tracks"],(32,6))
        if not ((tr[:,5]>=0)&(tr[:,5]<=1.)).all():raise ValueError("track confidence")
        self.key=m,c,s
        j=TIMES.index(tick)
        current=(a[None],u[None],tr[None])
        if not j:self.initial=current
        choice,index,z=self.model.batch(j,current,self.initial,[s],[self.previous],[True])
        fresh=a[-1,11]>.5 and a[-1,23]<.45
        self.previous=int(choice[0])
        r=dict(tick=tick,seconds=tick*.15,match=m,side=int(s),executed=False,recommend=self.previous,
            option=ACT[self.previous],status="ok" if fresh else "stale")
        if fresh:
            r.update(provisional=int(index[0]%3) if not j else None,
                 plans=z["value"][0,:3 if j else 9].tolist(),order=list(ACT),
                 target_now=pointer_record(z["location"][0,0],tr),horizons=[.6,1.2],
                 target_after={key:[pointer_record(p,tr) for p in z["location"][0,1+2*i:3+2*i]] for i,key in enumerate(ACT)},
                 directions=z["directions"][0].tolist(),classes=["stop","toward_us","toward_them","up","down","ended"],
                 changes={k:y.tolist() for k,y in zip(ACT[1:],z["reaction"][0])},
                 change_order=["different_anchor","different_skill","different_direction","different_avoidance"])
        self.next=32 if not j else None
        r["next"]=self.next
        return r
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input",type=Path);g.add_argument("--example",type=int)
    a=p.parse_args()
    if a.input:frames=[json.loads(r) for r in a.input.read_text("utf-8-sig").splitlines() if r.strip()]
    else:frames=read(OUT/"examples.json")[a.example]["frames"]
    s=Session()
    for v in frames:print(json.dumps(s.feed(v),allow_nan=False))
    if s.next is not None:raise ValueError("incomplete match")
if __name__=="__main__":main()
