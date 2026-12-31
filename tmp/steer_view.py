import json
from pathlib import Path
from collections import Counter
from statistics import median
def load(n):return json.loads(Path('rival_vision/results/phase/'+n+'.json').read_bytes())
s=load('steer');r=load('replan')
for t in (450,600):
    rows=[z for z in s["rows"].values() if z["arm"]=="continue" and z["admitted"] and z["now"]==t]
    print(t,Counter(v["same_window"] for v in rows),[(a,Counter(v["earliest_difference_ms"][a] for v in rows)) for a in ("side","main")])
    print("travel",[(min(vals),median(vals),max(vals)) for vals in zip(*(r["travel"]["xy_mm"] for r in rows))])
for k in ("pause","wait_out","straight"):
    rows=[z for z in r["rows"].values() if z[k] and z["arm"]=="continue"]
    print(k,Counter(z[k]["index"] for z in rows),sum(z[k]["different_images"]>0 for z in rows),set(z['mode'] for z in rows),Counter(z["clock"] for z in rows))
    print('min max',min(z[k]["score"]["progress"]-z["base"]["progress"] for z in rows),max(z[k]["score"]["progress"]-z["base"]["progress"] for z in rows))
    ret=[z for z in r["rows"].values() if z[k] and z["arm"]=="return"]
    print('margin',[(f(z[k]["score"]["margin"]-z["base"]["margin"] for z in ret)) for f in (min,median,max)],'cutoff delta',Counter(z[k]["score"]["end_ms"]-z["base"]["end_ms"] for z in ret))
a=load("stress")
print(a.keys())
for k in a["table"]:
    if "return" in k:print(k,[(l,v["guard"],v["overlap"]) for l,v in a["table"][k]["stock"].items()])
