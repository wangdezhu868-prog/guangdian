"""Read-only full match replay. Records the input-dependent plan; never sends motor commands."""
from pathlib import Path
import argparse
import numpy as np
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.reserve_inputs import features
from strategy_v2.reply294_policy import Planner,recommendations
from strategy_v2.whole294_stream import sample,parse,replay,write

ACTIONS=("continue","clear","deliver")
DIRECTIONS=("stop","defend","attack","up","down")
def describe(out):
    p=out["joint"][0].reshape(2,3,5,5)
    forecast={"continue":{"direction":out["original"][0].tolist()}}
    for i,name in enumerate(ACTIONS[1:]):
        forecast[name]=dict(direction=p[i].sum(-2).tolist(),change=out["turn"][0,i].tolist(),
            x_shift_order=["away_x","within_150_x","toward_x"],
            opponent_home_x_shift=out["effect"][0,i].tolist(),position_delta_ge_150=out["displaced"][0,i].tolist())
    for i,name in enumerate(ACTIONS):forecast[name]["position_m"]=out["movement"][0,i].tolist()
    return forecast
class ReplyPolicy(ReservePolicy):
    def __init__(self,team,*,models_root="models",reply_dir=None):
        if team not in ("red","white"):raise ValueError("team")
        d=Path(models_root)
        super().__init__(team,mode="observe",regular_model=d/"psro_br_2.onnx",
            golden_model=d/"ppo_generalist.onnx",models=d/"watch",end_models=d/"endplan",
            opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
            gain_model=d/"gain.onnx",pulse=d/"pulse",reserve=d/"reserve")
        self.planner=Planner(d/"reply294" if reply_dir is None else reply_dir,d/"reserve",False)

    def _reset_watch(self):
        super()._reset_watch()
        self.before=None
        self.expected=None

    def _point(self,i,ready):
        if i==0:
            self.before=None
            self.expected=None
            return super()._point(i,ready)
        late=i==2
        start=20 if late else 0
        if [j for j,v in self.slots]!=list(range(start,start+11)):raise ValueError("missing observation")
        history=np.stack([v for j,v in self.slots],1)
        if not late:self.before=history.copy()
        if not ready[0]:return 0,dict(reason="stale",recommended=0)
        prior=self.before if late else self.tape[:,-11:]
        if prior is None:raise ValueError("missing prior")
        x,p,h=features(history,self.regular.belief.tracks[None],self.side,self.state[:,0],
            np.array(self.path[:1]),np.array(self.path[1:2]),late)
        z,q=self.planner.run(dict(x=x,p=p,h=h,past=prior),late)
        move,plan,adv=recommendations(q["reply"],ready,late)
        old=int(recommendations(q["whole"],ready,late)[0][0])
        a=int(move[0])
        pos=x[0,-1,2:4]*np.array([3.,1.])
        item=dict(recommended=a,chosen=ACTIONS[a],frozen=old,actual_history=self.path[:i].copy(),
                  order=ACTIONS,heading_order=DIRECTIONS,horizons_s=[1.2,3.,6.],position_horizons_s=[3.,6.],
                  prior_direction=z["previous"][0].tolist(),expected_opponent_xy_m=z["prior"][0,:2].tolist(),
                  observed_opponent_xy_m=pos.tolist(),error_mm=float(np.linalg.norm(pos-z["prior"][0,:2])*1000.),
                  prediction=describe(z),advantages=adv[0].tolist(),q=q["reply"][0].tolist())
        if not late:
            self.expected=(a,int(plan[0]))
            item.update(tentative_111=int(plan[0]))
        elif self.expected is not None:
            same=self.expected[0]==self.path[1]
            item["same_path"]=same
            item["prior_plan"]=self.expected[1] if same else None
            item["changed"]=self.expected[1]!=a if same else None
        return a,item
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",choices=("red","white"),required=True)
    p.add_argument("--models",type=Path,default=Path("models"))
    p.add_argument("--out",type=Path,required=True)
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument("--sample",action="store_true")
    s.add_argument("--input",type=Path)
    args=p.parse_args()
    policy=ReplyPolicy(args.team,models_root=args.models)
    if args.sample:r=replay(policy,sample(args.team))
    else:
        with args.input.open(encoding="utf-8-sig") as f:r=replay(policy,parse(f))
    write(args.out,[r])
    print(len(r["windows"]),r["missed"],len(r["stops"]))
