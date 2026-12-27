"""One read-only observer with an early trajectory forecast and late intervention estimates."""
from pathlib import Path
import argparse
from strategy_v2.stable294_live import StablePolicy
from strategy_v2.stable294_routes import Routes
from strategy_v2.stable294_far import Estimate
from strategy_v2.reserve_inputs import features
import numpy as np
from strategy_v2.whole294_stream import replay,sample,parse,write

class FullObserver(StablePolicy):
    def __init__(self,team,*,models_root="models"):
        self.routes=Routes()
        self.remote=Estimate()
        super().__init__(team,models_root=models_root)
    def _reset_watch(self):
        super()._reset_watch()
        self.routes.reset()
        if not getattr(self,"_recording",False):
            self.archive=[]
            self.disabled=None
        elif self.archive and self.disabled is None:
            self.disabled=dict(reason="controller_reset",after=self.archive[-1]["index"])
    def _point(self,i,ready):
        act,report=super()._point(i,ready)
        if i in (1,2) and ready[0]:
            late=i==2
            rows=np.stack([v for j,v in self.slots],1)
            x,p,h=features(rows,self.regular.belief.tracks[None],self.side,self.state[:,0],
                           np.array(self.path[:1]),np.array(self.path[1:2]),late)
            arg=dict(x=x,p=p,h=h,past=self.before if late else self.tape[:,-11:],long=self.tape[:,::5])
            report["opponent_gate"]=self.remote.report(arg,late)
        return act,report
    def _forecast(self,car,summary,post,kin,t):
        prev=self.filled
        if not super()._forecast(car,summary,post,kin,t):return False
        if prev<=160 and self.disabled is None:
            if self.filled==prev+1:
                if self.routes.last!=(prev-1 if prev else None):
                    self.disabled=dict(reason="history_gap",at=t)
                else:
                    try:record=self.routes.update(prev,self.tape[0,prev])
                    except (ValueError,RuntimeError) as e:self.disabled=dict(reason=type(e).__name__,at=t)
                    else:
                        record["observed_s"]=float(t)
                        self.archive.append(record)
            elif t>=prev*.6+.15-1.e-7:
                self.disabled=dict(reason="missing_sample",index=prev,at=float(t))
        return True
def observe(policy,data):
    if getattr(policy,"_recording",False):raise ValueError("active game")
    policy.archive=[];policy.disabled=None
    policy._recording=True
    try:report=replay(policy,data)
    finally:policy._recording=False
    report.update(route_forecasts=policy.archive,disabled=policy.disabled,frame="own goal left; x along field, y from midline; meters",
        time_note="indices 0 to 160; forecast endpoints 1.2, 3, 6 seconds after current observation")
    assert len(report["route_forecasts"])<=161 and not any(v["executed"] for v in report["windows"])
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",choices=("red","white"),required=True)
    p.add_argument("--models",type=Path,default=Path("models"))
    p.add_argument("--out",type=Path,required=True)
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument("--sample",action="store_true")
    s.add_argument("--input",type=Path)
    args=p.parse_args()
    controller=FullObserver(args.team,models_root=args.models)
    if args.sample:r=observe(controller,sample(args.team))
    else:
        with args.input.open(encoding="utf-8-sig") as f:r=observe(controller,parse(f))
    write(args.out,[r])
    print(len(r["route_forecasts"]),len(r["windows"]),r["missed"],len(r["stops"]))
if __name__=="__main__":main()
