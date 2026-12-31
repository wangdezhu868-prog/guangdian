import json,collections
from hardware_v3.coast import return_blind as b,return_log
rows=json.loads(b.OUT.read_bytes())['rows']
for scene in b.LAYOUTS:
 for arm in b.field.m.FACES:
  part=[r for r in rows if r['layout']==scene and r['arm']==arm]
  print(arm,scene)
  for direct in ('in','out'):
   rs=[r for r in part if r['lane'].startswith(direct+'_')]
   scores=b.summarize(rs)
   print(direct, [(n, s["targets"],s['early_correct'],s['success'],s['admitted'],s["incoming_goal"],s["piece_first"]) for n,s in scores.items() if n in ('visible_rear','all_rear','visible_track')])
   print('first',[(key,sum(1 for r in rs if r["visible"][key]["first"] and r["visible"][key]["first"]<min(r["due"],r["paths"]["hold"]["first_ms"] or 9999))) for key in ('visible','center_visible')])
from pathlib import Path
p=Path("rival_vision/results/phase")
data=json.loads((p/'stress.json').read_bytes())
for name,line in data['table'].items():
 if 'return' in name: print(name,{src:{mode:(r['guard'],r['overlap'],r['worst'],r['nominal'],r['steps']) for mode,r in v.items()} for src,v in line.items()})
for r in json.loads((p/'holdout.json').read_bytes())['summary'].values():
 z=r['host'];print(z['n'],z['clear'],z['contact'],z['reasons'])
print('probe')
m=b.field.sim.field()
sources,_=b.sources()
rig=b.return_view.ReturnView()
for case in ['short','center','long']:
 z=sources[case,'in_top',-1,1]
 def sense(ms,car,p):
  if p[1] and (990>p[1][0]>850):
   print(case,ms,car,p[1],rig.observe(car,[p[1]],details=True)['pieces'])
 result=b.field.run(m,z,'release',1050,[],sense)
