from contextlib import nullcontext
from rival_vision import cross_probe as p,cross_probe_run as runs,probe_deadline as early
from pathlib import Path
import json
def timeline(seed,dx,arm,cut=None):
 name=f"{seed}_{dx}_return_{arm}_fixed.json.gz"
 path=p.ROOT/"matches"/name if cut is None else p.ROOT/"deadlines"/f"{cut}_{name}"
 z=runs.unpack(path)
 with (nullcontext() if cut is None else early.earlier(cut)):
    _,car,_=p.replay(z)
 assert z['end_reason']=='horizon' or z['end_reason']=='camera_depth'
 end=5*(len(car.history)-1)
 rows=[]
 fix=None
 for t in range(0,1951,50):
    tm=min(t,end)
    own=car.history[tm//5]
    x,y=p.c.path("return",dx,tm/1000)
    i=min(tm//150,len(z["moving_samples"])-1)
    pair=z["rows"][i]["observation"]
    fresh=pair.get('fix') if pair else None
    if fresh:fix=fresh
    act=z["moving_samples"][i]["motion"]
    vx,vy=act["applied"]["vx_m_s"],act["applied"]["vy_m_s"]
    gap=max(abs(x-own[0]),abs(y-own[1]))-328
    r=[tm,*[round(v,2) for v in [*own,x,y,gap]],act["guard"]["action"],round(vx*1000),round(vy*1000)]
    if fix:r.extend([round(fix["xy"][0],2),round(fix["xy"][1],2),round(fix["time_s"]*1000)])
    rows.append(r)
 print(name,end,"limits",[(min(r[i] for r in rows),max(r[i] for r in rows)) for i in range(1,6)],"last",rows[-1])
 return rows
v=[[timeline(738906,415,'watch'),timeline(738906,415,'watch',450)],
   [timeline(726161,475,'native'),timeline(726161,475,'watch')],
   [timeline(738902,475,'burst'),timeline(738902,475,'watch')]]
Path('tmp/probe_frames.json').write_text(json.dumps(v,separators=(",",":")),encoding="utf8")
