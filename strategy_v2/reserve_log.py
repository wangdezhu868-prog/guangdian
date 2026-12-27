"""Read-only SensorLoop replay from one match JSONL. No serial, GPIO or driver interfaces."""
from pathlib import Path
import argparse,json,math
import numpy as np
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.reserve_live import ReservePolicy
from strategy_v2.reserve_back_live import BackwardPolicy

def controller(folder,team,method="network"):
    d=Path(folder)
    opts=dict(regular_model=d/"psro_br_2.onnx",golden_model=d/"ppo_generalist.onnx",models=d/"watch",
       end_models=d/"endplan",opponent_model=d/"opponent.onnx",adapt_model=d/"adapt.onnx",flow_model=d/"flow.onnx",
       gain_model=d/"gain.onnx",pulse=d/"pulse",reserve=d/"reserve")
    if team not in ("red","white"):raise ValueError("team")
    if method=="network":return ReservePolicy(team,mode="observe",**opts)
    return BackwardPolicy(team,method=method,record_only=True,**opts)
def feed(loop,v):
    if not isinstance(v,dict) or set(v)-{"tick","pose","camera","radar"}:raise ValueError("frame keys")
    now=float(v["tick"])
    if not math.isfinite(now) or now<0 or now>120.0000001:raise ValueError("seconds")
    for k in ("pose","camera","radar"):
        if k not in v:continue
        a=v[k]
        if not isinstance(a,dict):raise ValueError("measurement")
        t=float(a["time"])
        if k=="pose":ok=loop.pose(t,a["xy"])
        elif k=="radar":ok=loop.radar(t,a["xy"],a.get("velocity"))
        else:
            if a.get("frame")!="field" or a.get("units")!="mm" or not isinstance(a.get("pieces"),list):
                raise ValueError("camera must be a complete rectified frame")
            ok=loop.camera(t,dict(frame="field",units="mm",pieces=a["pieces"]))
        if not ok:raise ValueError(k+" out of order or repeated")
    return loop.tick(now)
def replay(car,rows):
    loop=SensorLoop(car)
    signals={}
    windows=[];stops=[];count=0
    last=-1.
    for i,v in enumerate(rows,1):
        try:
            now=float(v["tick"])
            if now<=last:raise ValueError("timestamps must increase")
            result=feed(loop,v)
        except (TypeError,KeyError,ValueError,OverflowError,IndexError) as exc:
            raise ValueError("record "+str(i)+" "+str(exc)) from exc
        last=now
        count+=1
        reason=result.get("decision_reason","none")
        signals[reason]=signals.get(reason,0)+1
        if result.get("action")=="stop":
            if result["vx_m_s"]!=0 or result["vy_m_s"]!=0:raise RuntimeError("stop without zero speed")
            stops.append([now,reason])
        if car.reports and abs(car.reports[-1]["t"]-now)<1.e-7:
            item=car.reports[-1].copy()
            if item["executed"]!=0 or car.released:raise RuntimeError("requires observe mode")
            item.update(ages=result.get("sample_age_s"))
            windows.append(item)
    if count==0:raise ValueError("empty log")
    return dict(records=count,last=last,windows=windows,missed=[t for i,t in enumerate([102,105,111]) if not any(w["index"]==i for w in windows)],
        stops=stops,reasons=signals,observation_only=True)

def sample(team,drop=None):
    sign=1 if team=="red" else -1
    for i in range(800):
        t=i*.15
        row=dict(tick=t+.04,pose=dict(time=t,xy=[1500-sign*1110,995]),
           radar=dict(time=t,xy=[1500+sign*(1000-12*(i%50)),1050],velocity=[0,0]),
           camera=dict(time=t,frame="field",units="mm",pieces=[dict(x=1500-sign*1190,y=920,team=team,value=3)]))
        if drop is not None and 690<=i<695:row.pop(drop)
        yield row
def write(path,lines):
    with Path(path).open("x",encoding="utf8") as f:
        for item in lines:f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+"\n")
def parse(f):
    for i,line in enumerate(f,1):
        try:yield json.loads(line)
        except ValueError as e:raise ValueError("invalid JSON on line "+str(i)) from e
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--team",choices=["red","white"],required=True)
    cli.add_argument("--models",type=Path,default=Path("models"))
    cli.add_argument("--method",choices=["network","exact","max","greedy","only111"],default="network")
    cli.add_argument("--out",type=Path,required=True)
    inp=cli.add_mutually_exclusive_group(required=True)
    inp.add_argument("--sample",action="store_true")
    inp.add_argument("--input",type=Path)
    a=cli.parse_args()
    if a.sample:write(a.out,sample(a.team))
    else:
        with a.input.open("r",encoding="utf-8-sig") as f:r=replay(controller(a.models,a.team,a.method),parse(f))
        write(a.out,[r])
        print(a.team,r["records"],len(r["windows"]),r["missed"],len(r["stops"]))
