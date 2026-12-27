"""Portable CPU tactics for the 294 mm rover. The CLI only replays logs and never dispatches commands."""
from pathlib import Path
import argparse
import numpy as np
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.relay_rules import release
from strategy_v2.reserve_inputs import features
from strategy_v2.reserve_backward import restore,select,design,infer
from strategy_v2.whole294_plan import Forecast,pick
from strategy_v2.whole294_stream import parse,replay,write,sample
DIRECTIONS=("stop","home","attack","up","down")
TACTICS=("continue","clear","deliver")
MODES=("read","whole","selective","no_first","last_only","first_late","first_mid","response","independent","forest","blend")
def describe(y):
    # At each horizon the baseline is shared by the two alternative joint distributions.
    directions=y["joint"][0].reshape(2,3,5,5).sum(-2)
    original=y["original"][0]
    out={"continue":{"direction":original.tolist()}}
    for j,key in enumerate(TACTICS[1:]):
        out[key]=dict(direction=directions[j].tolist(),change=y["shift"][0,j].tolist(),
                      location_difference_mm_3s=1000.*float(y["distance"][0,j]),
                      location_difference_ge150_3s=float(y["event"][0,j,1::2].sum()),
                      joint_change_and_ge150_3s=float(y["event"][0,j,3]),
                      delta_distribution=y["gain"][0,j].tolist())
    return out

class WholePolicy(ReservePolicy):
    def __init__(self,team,*,method="whole",record_only=True,models_root="models"):
        if team not in ("red","white") or method not in MODES or type(record_only) is not bool:raise ValueError("settings")
        d=Path(models_root)
        super().__init__(team,mode="observe" if record_only else "reserve",regular_model=d/"psro_br_2.onnx",
            golden_model=d/"ppo_generalist.onnx",models=d/"watch",end_models=d/"endplan",
            opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
            gain_model=d/"gain.onnx",pulse=d/"pulse",reserve=d/"reserve")
        self.forecaster=Forecast(d/"whole294")
        self.choices=[restore(v,d/"reserve") for v in ("greedy","late")]
        self.method=method

    def _reset_watch(self):
        super()._reset_watch()
        self.first_forecast=None

    def _point(self,i,ready):
        item=dict(method=self.method)
        if i==0:
            y,tree=self.pulse.forecast(self.tape)
            first=int(release(self.tape,self.state[:,0],ready,tree[:,:2])[0])
            request=0 if self.method in ("read","no_first","last_only") else first
            pred={key:dict(direction=y[2][0,j].tolist()) for j,key in enumerate(("continue","probe","direct"))}
            for j,key in enumerate(("probe","direct")):pred[key]["change"]=y[3][0,j].tolist()
            self.first_forecast=y[2][0,:,2].copy() if ready[0] else None
            item.update(delta=tree[0,:2].tolist(),selective=first,recommended=request,
                        prediction=pred if ready[0] else None,horizons=[1.2,3.,6.],direction_order=DIRECTIONS)
            return request,item
        if not ready[0]:
            return 0,dict(**item,recommended=0,prediction=None,reason="stale")
        late=i==2
        start=20 if late else 0
        if [s for s,_ in self.slots]!=list(range(start,start+11)):raise ValueError("interrupted history")
        x,p,h=features(np.stack([a for _,a in self.slots],1),self.regular.belief.tracks[None],self.side,self.state[:,0],
                       np.array(self.path[:1]),np.array(self.path[1:2]),late)
        y,_,scores=self.forecaster.run(x,p,h,late)
        old=infer(design(dict(x=x,p=p,h=h)),self.choices[i-1])
        if not np.isfinite(old).all():raise ValueError("invalid control value")
        greedy=int(select(old,ready)[0])
        picks={k:int(pick(q,ready)[0]) for k,q in scores.items()}
        chosen=picks.get(self.method,greedy)
        if self.method in ("read","selective") or (not late and self.method in ("last_only","first_late")) or (late and self.method=="first_mid"):
            chosen=0
        item.update(recommended=chosen,history=list(map(int,self.path[:i])),action=TACTICS[chosen],
                    greedy=greedy,proposals=picks,advantage=old[0,1:].tolist(),
                    alternative_advantage={k:q[0].tolist() for k,q in scores.items()},prediction=describe(y),
                    horizons=[1.2,3.,6.],direction_order=DIRECTIONS)
        if not late and self.first_forecast is not None:
            # Both compare t=108 for the executed opening, assuming no new intervention at 105.
            a=self.first_forecast[self.path[0]]
            b=y["original"][0,1]
            item["revision_108"]=dict(executed_102=int(self.path[0]),prior=a.tolist(),updated=b.tolist(),
                                      total_variation=float(.5*abs(a-b).sum()))
        return chosen,item
if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--team",choices=("red","white"),required=True)
    cmd.add_argument("--method",choices=MODES,default="whole")
    cmd.add_argument("--models",type=Path,default=Path("models"))
    cmd.add_argument("--out",type=Path,required=True)
    src=cmd.add_mutually_exclusive_group(required=True)
    src.add_argument("--input",type=Path)
    src.add_argument("--sample",action="store_true")
    opt=cmd.parse_args()
    vehicle=WholePolicy(opt.team,method=opt.method,models_root=opt.models)
    if opt.sample:result=replay(vehicle,sample(opt.team))
    else:
        with opt.input.open(encoding="utf-8-sig") as f:result=replay(vehicle,parse(f))
    write(opt.out,[result])
    print(len(result["windows"]),result["missed"],len(result["stops"]))
