from pathlib import Path
from collections import Counter
import json,gzip
def read(k):
    return json.loads(Path(k).read_bytes())
root="rival_vision/results/phase/"
s=read(root+"score.json")
records=[]
for key,r in s["table"].items():
    if not r["history"]:continue
    z=json.loads(gzip.decompress(Path(root+"matches/"+key+".json.gz").read_bytes()))
    for t,h in r["history"].items():
        i=int(t)//150
        b=z["samples"][i]["motion"]
        a=z["trace"]["rows"][i]
        p=[v for v in z["packets"] if v.get("side_ready",3000)<=int(t)]
        edge=[v['event']['proposal'] for v in p[-4:]]
        line=[round(x["box"][0]) if x else "-" for x in edge]
        records.append((z["key"][2],h["historical"],h["admitted"],b['guard']['action'],int(t),key,line,a['policy_execution']['route_input']['remaining_mm'][0],h['age_ms']))
print(len(records),Counter(v[:4] for v in records))
print(Counter((v[4],v[0],v[1]) for v in records if v[2]))
for r in [v for v in records if v[2]][:12]:print(r)
for k in s['totals']:
    if k.startswith('held'):
        print(k,[(m,r['historical'],r['admitted'],r['delta'],r["progress_pairs"]) for m,r in s['totals'][k].items()])
h=read(root+'holdout.json')
for k,group in h['summary'].items():
    print(k,[(m,v['fix'],v['retreat'],list(v['triggers'].values())) for m,v in group.items()])
w=read('hardware_v3/coast/return_window.json')
for key,report in w['summary'].items():
    print(key,[(v["both"],v["gained"],v["lost"],v["incoming_goal"],v["own"],v["admitted"]) for k,v in report["scores"].items() if k in ("hold","long_visible_track","long_visible_hybrid")])
print('max',max(v['start_x_mm'] for v in w['free']),max(v['position_error_mm'] for v in w['free']))
screen=read('hardware_v3/coast/return_screen.json')
for k,v in screen['summary'].items():
    print(k, [r["scores"]["hold"]["both"] for r in v.values()])
