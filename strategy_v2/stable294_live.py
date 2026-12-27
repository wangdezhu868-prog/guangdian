"""Read-only full match replay. Records the input-dependent plan; never sends motor commands."""
from pathlib import Path
import argparse
import numpy as np
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.reserve_inputs import features
from strategy_v2.stable294_policy import Ensemble,decide,goodness,LIMIT
from strategy_v2.reserve_backward import restore,design,select,infer
from strategy_v2.whole294_stream import sample,parse,replay,write

ACTIONS=("continue","clear","deliver")
DIRECTIONS=("stop","defend","attack","up","down")
def forecast(out,late):
    natural=out["natural"][0].mean(0)
    other=out["response"][0].mean(0).reshape(2,3,5,5).sum(-2)
    rows={}
    for i,action in enumerate(ACTIONS):
        # At 111 s, the three latent slots are repeated targets. Report a single average.
        def collapse(key):
            v=out[key][0,:,i].mean(0)
            return (v.mean(0) if late else v).tolist()
        rows[action]=dict(direction=(natural if i==0 else other[i-1]).tolist(),
           p_change=(np.zeros(3) if i==0 else out["prob_turn"][0,:,i-1].mean(0)).tolist(),
           alert=collapse("warning"),flow_points=(np.asarray(collapse("movement"))*10).tolist(),
           wdl_loss_first=collapse("wdl"))
    return rows

class StablePolicy(ReservePolicy):
    def __init__(self,team,*,models_root="models",history_dir=None):
        if team not in ("red","white"):raise ValueError("team")
        d=Path(models_root)
        super().__init__(team,mode="observe",regular_model=d/"psro_br_2.onnx",
            golden_model=d/"ppo_generalist.onnx",models=d/"watch",end_models=d/"endplan",
            opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
            gain_model=d/"gain.onnx",pulse=d/"pulse",reserve=d/"reserve")
        self.planner=Ensemble(d/"stable294" if history_dir is None else history_dir)
        self.frozen=[restore(k,d/"reserve") for k in ("greedy","late")]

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
        arg=dict(x=x,p=p,h=h,past=prior,long=self.tape[:,::5])
        z=self.planner.run(arg,late)
        baseline=select(infer(design(arg),self.frozen[int(late)]),ready)
        acts=decide(z,baseline,ready,late)
        move,plan=acts["safe_net"]
        old=int(baseline[0])
        a=int(move[0])
        free=int(acts["free_net"][0][0])
        q,pair,alarm=goodness(z,late)
        edge=pair[0,:,free,0]-pair[0,:,old,0]
        warning=alarm[0,:,free,0]-alarm[0,:,old,0]
        reason=("agreement" if free==old else "accepted" if free==a else
                "insufficient_margin" if min(edge)<=LIMIT else "increased_warning")
        pos=x[0,-1,2:4]*np.array([3.,1.])
        expected=z["prior"][0].mean(0)
        item=dict(recommended=a,chosen=ACTIONS[a],frozen=old,proposal=free,actual_history=self.path[:i].copy(),
                  reason=reason,min_edge=float(min(edge)),mean_change_in_alert=float(warning.mean()),
                  order=ACTIONS,heading_order=DIRECTIONS,horizons_s=[1.2,3.,6.],
                  flow_order=("own_out","own_in","rival_out","rival_in"),
                  prior_direction=z["intent"][0].mean(0).tolist(),expected_opponent_xy_m=expected.tolist(),
                  observed_opponent_xy_m=pos.tolist(),error_mm=float(np.linalg.norm(pos-expected)*1000.),
                  prediction=forecast(z,late),q=q["free_net"][0].mean(0).tolist())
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
    policy=StablePolicy(args.team,models_root=args.models)
    if args.sample:r=replay(policy,sample(args.team))
    else:
        with args.input.open(encoding="utf-8-sig") as f:r=replay(policy,parse(f))
    write(args.out,[r])
    print(len(r["windows"]),r["missed"],len(r["stops"]))
