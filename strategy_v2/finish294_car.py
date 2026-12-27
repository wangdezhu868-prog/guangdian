"""Read-only 36 s CART selector and three-step early adviser. Never commands a robot."""
from pathlib import Path
from time import perf_counter
import argparse,json
import numpy as np
from strategy_v2.finish294 import forecast,CONTROLLERS,choose_command,OUT,read,sha
from strategy_v2.early294_fit import predict as trees
from strategy_v2.anticipate294 import OPTIONS,model
from strategy_v2.pilot294 import preview,models,sample,observe,write,parse
from strategy_v2.stable294_observe import FullObserver
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_backward import infer,design,select

TIMES=(36,60,90)
class Router:
    def __init__(self):
        self.slot=0
        self.choice=None
    def query(self,seconds,tape,plan):
        if self.slot>=3:raise ValueError("closed")
        j=self.slot
        self.slot=3
        start=perf_counter()
        x=np.ascontiguousarray(tape,dtype="f")
        p=np.ascontiguousarray(plan,dtype="f")
        if (seconds!=TIMES[j] or x.shape!=(11,58) or p.shape!=(16,) or not np.isfinite(x).all()
            or not np.isfinite(p).all() or not np.isin(x[:,6],[0.,1.]).all() or not np.isin(p[0],np.arange(10))
            or not np.allclose(120*x[:,20],seconds+.6*np.arange(-10,1),atol=.0001,rtol=0)):
            raise ValueError("wrong checkpoint or incomplete local history")
        x,p=x[None],p[None]
        d={}
        if j==0:
            val=forecast(x,p,method="cart")
            self.choice=int(val["controller"][0])
            d["selection"]={k:val[k][0].tolist() for k in ("win_delta","alert_delta")}
        ready=x[0,-1,6]>.5
        if not ready or self.choice==0:
            a=0
        elif self.choice==1:
            pred,risk,response=trees(x,p)
            a=int(pred[0])
            d["tree"]=dict(paired=risk[0].tolist(),reaction=response[0].tolist(),
                  order=["turn","back","leave","extra_back","extra_leave"],horizons=[1.2,3.,6.])
        else:
            d["anticipate"]=preview(x,p)
            a=d["anticipate"]["recommended"]
        self.slot=j+1
        return dict(t=seconds,controller=CONTROLLERS[self.choice],controller_id=self.choice,
           recommended=a,option=OPTIONS[a],executed=0,status="ok" if ready else "stale",
           ms=(perf_counter()-start)*1.e3,**d)

def align(tape,seconds):
    # Timestamp for the model means the scheduled decision slot. Keep actual timestamps separately.
    x=np.array(tape,dtype="f",copy=True)
    if x.shape!=(11,58):raise ValueError("incomplete observation")
    planned=seconds+.6*np.arange(-10,1)
    actual=x[:,20].astype(float)*120.
    offsets=actual-planned
    if not np.isfinite(actual).all() or (offsets<-.0001).any() or (offsets>=.15).any():raise ValueError("sample outside decision slot")
    x[:,20]=planned/120.
    return x,actual
class Car(FullObserver):
    def __init__(self,team,models_root="models"):
        super().__init__(team,models_root=models_root)
        model()
    def _reset_watch(self):
        super()._reset_watch()
        self.router=Router()
    def _forecast(self,car,summary,post,kin,t):
        i=self.filled
        if not super()._forecast(car,summary,post,kin,t):return False
        if i in (60,100,150) and self.filled==i+1 and self.disabled is None:
            try:
                seconds=int(i*.6)
                x,actual=align(self.tape[0,i-10:i+1],seconds)
                d=self.router.query(seconds,x,self.state[0])
                d["observed_seconds"]=actual.tolist()
                d["last_offset_ms"]=float(1000*(actual[-1]-seconds))
                if self.archive[-1]["index"]!=i:raise ValueError("history")
                self.archive[-1]["cart36"]=d
            except (ValueError,RuntimeError,IndexError) as e:
                self.disabled=dict(reason=str(e),at=float(t))
        return True
    def _point(self,i,ready):
        # Same selective opener and greedy/late whole294 trees used in shift294_trial.Whole.
        if i==0:return ReservePolicy._point(self,i,ready)
        late=i==2
        if [j for j,_ in self.slots]!=list(range(20 if late else 0,31 if late else 11)):
            raise ValueError("missing observations")
        x,p,h=features(np.stack([a for _,a in self.slots],1),self.regular.belief.tracks[None],self.side,
            self.state[:,0],np.array(self.path[:1]),np.array(self.path[1:2]),late)
        score=infer(design(dict(x=x,p=p,h=h)),self.frozen[int(late)])
        if not np.isfinite(score).all() or (score[:,0]!=0).any():raise ValueError("whole estimate")
        a=int(select(score,ready)[0])
        return a,dict(recommended=a,method="whole",delta=score[0].tolist())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",choices=("red","white"),required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--models",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample",action="store_true");g.add_argument("--input",type=Path)
    a=p.parse_args()
    with models(a.models) as folder:
        car=Car(a.team,folder)
        if a.sample:r=observe(car,sample(a.team))
        else:
            with a.input.open(encoding="utf-8-sig") as f:r=observe(car,parse(f))
    items=[k["cart36"] for k in r["route_forecasts"] if "cart36" in k]
    assert not any(v["executed"] for v in items+r["windows"])
    r.update(cart36=items,early_missing=[k for k in TIMES if k not in {v["t"] for v in items}],
            note="Read-only fixed log. Actions are NOT inserted into later inputs. New Car per game.")
    write(a.out,[r])
    print([v["controller"] for v in items],[v["recommended"] for v in items],r["disabled"],r["early_missing"],len(r["windows"]))
if __name__=="__main__":main()
