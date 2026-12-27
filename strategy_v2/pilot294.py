"""CPU-only local sensor replay for Mini. Does not open serial ports or execute the reviewed suggestions.
Usage: python -B -m strategy_v2.pilot294 --team red --sample --out red.jsonl
"""
from pathlib import Path
import argparse
from time import perf_counter
import numpy as np
from strategy_v2.fuse294_live import Observer,models,observe,parse,write,sample
from strategy_v2.anticipate294 import forecast,choose,OPTIONS,model
from strategy_v2.watch_live import ERRORS

EARLY=(60,100,150)
def preview(tape,state):
    if tape.shape!=(1,11,58) or state.shape!=(1,16):raise ValueError("single car")
    idx=int(round(float(tape[0,-1,20])*200))
    if idx not in EARLY:raise ValueError("decision time")
    times=120.*tape[0,:,20]
    offset=times-.6*np.arange(idx-10,idx+1)
    if (offset<-.0001).any() or (offset>=.15001).any():raise ValueError("history gap")
    if tape[0,-1,6]<=.5:return dict(status="stale",recommended=0,executed=0)
    begin=perf_counter()
    z=forecast(tape,state)
    a=int(choose(z,np.ones(1,bool))[0])
    u={k:v.mean(1)[0] for k,v in z.items()}
    pred=[]
    for j,name in enumerate(OPTIONS[1:]):
        g=u["gate"][j]
        pred.append(dict(option=name,opponent_direction=u["counter"][j].reshape(3,5,5).sum(-2).tolist(),
             p_turn=u["change"][j].tolist(),p_guard_if_continuing=g[:,2:].sum(-1).tolist(),
             p_occupy_only_after=g[:,1].tolist(),p_vacant_only_after=g[:,2].tolist(),
             delta_margin=u["credit"][j].tolist(),minimum_9s6=float(z["credit"][0,:,j,-1].min()),
             p_alert=float(u["warning"][j+1])))
    return dict(status="ok",time_s=round(float(times[-1]),4),recommended=a,option=OPTIONS[a],executed=0,
        on_continue=u["origin"].tolist(),p_alert_continue=float(u["warning"][0]),alternatives=pred,
        heading_order=["stop","home","attack","up","down"],heading_times=[1.2,3.,6.],
        margin_times=[1.2,3.,6.,9.6],latency_ms=1000.*(perf_counter()-begin))

class Pilot(Observer):
    def __init__(self,team,*,models_root="models"):
        super().__init__(team,models_root=models_root)
        model()  # initialize the inference session before the first scheduled observation
    def _forecast(self,car,summary,post,kin,t):
        before=self.filled
        if not super()._forecast(car,summary,post,kin,t):return False
        if before in EARLY and self.filled==before+1 and self.disabled is None:
            if not self.archive or self.archive[-1]["index"]!=before:raise ValueError("recording gap")
            try:
                value=preview(self.tape[:,before-10:before+1],self.state)
            except ERRORS as e:
                value=dict(status=type(e).__name__,recommended=0,executed=0)
            self.archive[-1]["early"]=value
        return True

def run(controller,data):
    r=observe(controller,data)
    log=[v["early"] for v in r["route_forecasts"] if "early" in v]
    r.update(early=log,early_note="Shadow only. 36, 60, 90 s. Missing windows are not reconstructed.",
             early_missing=[j*.6 for j in EARLY if not any(v["index"]==j and "early" in v for v in r["route_forecasts"])])
    assert all(x["executed"]==0 for x in log)
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",choices=("red","white"),required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--models",type=Path)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample",action="store_true")
    src.add_argument("--input",type=Path)
    args=p.parse_args()
    with models(args.models) as d:
        driver=Pilot(args.team,models_root=d)
        if args.sample:r=run(driver,sample(args.team))
        else:
            with args.input.open(encoding="utf-8-sig") as f:r=run(driver,parse(f))
        write(args.out,[r])
    print(len(r["route_forecasts"]),[t["status"] for t in r["early"]],len(r["windows"]),r["missed"],len(r["stops"]))
if __name__=="__main__":main()
