"""CPU shadow adapter. Entire online feature path is shared with the held-out evaluator."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from strategy_v2.fuse294_fields import (ROOT,PRIOR,trajectories,gate_fields,encoder,
                                        select,infer,design,decide,read,digest)
from strategy_v2.fuse294_policy import Residual,plan
from strategy_v2.stable294_observe import FullObserver,observe,parse,sample,write
from strategy_v2.stable294_live import ACTIONS,DIRECTIONS,forecast
from strategy_v2.reserve_inputs import features

@contextmanager
def models(folder=None):
    path=Path(folder) if folder else ROOT.parent/"models"
    if folder or (path/"stable294/history.onnx").exists():
        yield path
        return
    src=PRIOR/"mini294_stable_lab.zip"
    if digest(src)!=read(PRIOR/"bundle.json")["sha256"]:raise ValueError("models bundle changed")
    with TemporaryDirectory() as tmp,ZipFile(src) as z:
        for name in z.namelist():
            if name.startswith("models/") and name.endswith((".onnx",".npz",".json")):
                z.extract(name,tmp)
        yield Path(tmp)/"models"

class Observer(FullObserver):
    def __init__(self,team,*,models_root="models"):
        super().__init__(team,models_root=models_root)
        self.residual=Residual()
    def _reset_watch(self):
        super()._reset_watch()
        self.echo=self.route_features=None

    def _point(self,i,ready):
        if i==0:
            self.echo=self.route_features=None
            return super()._point(i,ready)
        if self.disabled is not None:raise ValueError("route stream gap")
        late=i==2
        if late and not ready[0]:return 0,dict(reason="stale",recommended=0)
        begin=20 if late else 0
        if [j for j,v in self.slots]!=list(range(begin,begin+11)):raise ValueError("missing observation")
        x0=np.stack([v for j,v in self.slots],1)
        if not late:
            self.before=x0.copy()
            self.route_features=trajectories(self.tape,self.routes)
        if self.before is None or self.route_features is None or (late and self.echo is None):
            raise ValueError("missing prior")
        x,p,h=features(x0,self.regular.belief.tracks[None],self.side,self.state[:,0],
                   np.array(self.path[:1]),np.array(self.path[1:2]),late)
        arg=dict(x=x,p=p,h=h,past=self.before if late else self.tape[:,-11:],long=self.tape[:,::5])
        z=self.planner.run(arg,late)
        frozen=infer(design(arg),self.frozen[int(late)])
        baseline=select(frozen,ready)
        fields,echo=encoder(arg,z,late,frozen,ready,self.echo)
        if not late:self.echo=echo
        if not ready[0]:
            if not late:self.expected=None
            return 0,dict(reason="stale",recommended=0)
        fields["extra"]=np.column_stack([self.route_features,gate_fields(arg,late,self.remote)]).astype("f")
        y=self.residual.predict(fields)
        result=plan(z,y,baseline,ready,late)
        a=int(result["now"][0])
        old=int(baseline[0])
        proposed=int(result["proposal"][0])
        reason="agreement" if old==proposed else "accepted" if a==proposed else (
            "insufficient_margin" if result["edge"][0]<=.025 else "increased_warning")
        mean_gate=decide(z,baseline,ready,late)["mean_gate"]
        joint=y["gate"].mean(1)[0]
        modified=y["turn"].mean(1)[0]
        pos=x[0,-1,2:4]*np.array([3.,1.])
        expected=z["prior"][0].mean(0)
        prior=forecast(z,late)
        item=dict(recommended=a,chosen=ACTIONS[a],reason=reason,actual_history=self.path[:i].copy(),
            frozen=old,proposal=proposed,mean_gate=int(mean_gate[0][0]),
            edge=float(result["edge"][0]),risk_delta=float(result["risk"][0]),
            order=ACTIONS,heading_order=DIRECTIONS,horizons_s=[1.2,3.,6.],
            prior_direction=z["intent"][0].mean(0).tolist(),expected_opponent_xy_m=expected.tolist(),
            observed_opponent_xy_m=pos.tolist(),error_mm=float(np.linalg.norm(pos-expected)*1000.),
            opponent_gate=self.remote.report(arg,late),prior_model=prior,q=result["table"][0].tolist(),
            counterfactual={act:dict(p_shift=modified[j].tolist(),
                  p_would_guard=(joint[j,:,2]+joint[j,:,3]).tolist(),
                  p_guard_after=(joint[j,:,1]+joint[j,:,3]).tolist(),
                  p_induce_return=joint[j,:,1].tolist(),p_induce_exit=joint[j,:,2].tolist())
                  for j,act in enumerate(ACTIONS)})
        if not late:
            self.expected=(a,int(result["next"][0]))
            item.update(tentative_111=self.expected[1])
        elif self.expected is not None:
            same=self.expected[0]==self.path[1]
            item.update(same_path=same,prior_plan=self.expected[1] if same else None,
                        changed=self.expected[1]!=a if same else None)
        return a,item

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team",choices=("red","white"),required=True)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    choose=parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--sample",action="store_true")
    choose.add_argument("--input",type=Path)
    a=parser.parse_args()
    with models(a.models) as folder:
        c=Observer(a.team,models_root=folder)
        if a.sample:r=observe(c,sample(a.team))
        else:
            with a.input.open(encoding="utf-8-sig") as f:r=observe(c,parse(f))
        write(a.out,[r])
        print(len(r["route_forecasts"]),len(r["windows"]),r["missed"],len(r["stops"]))
if __name__=="__main__":main()
