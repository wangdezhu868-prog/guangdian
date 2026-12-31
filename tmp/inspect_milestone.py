import json
from pathlib import Path
from rival_vision import lane_scan as scan, lane_shadow as shadow
z=scan.scan()
scan.verify(z,scan.OUT,False)
a=shadow.analyze(shadow.read('rival_vision/results/phase/matches/8130000_415_continue_watch_fixed_nominal_host.json.gz'))
print('live',a['counts'])
v=json.loads((scan.OUT.parent/'pulse.json').read_bytes())
print('pulses',len(v['cases']),len(v['cohorts']['retreated']))
for name in ('inner','inner_twice','retreated'):
 group=v['summary'][name]
 case=group['continue']
 print(name,case['joint_no_contact'],[k for k in v['cohorts'][name] if 'return' not in k][:2])
 print('old return',[(k,i['stress']['observed']) for k,i in group['return']['arms'].items()])
 for key,r in case['arms'].items():
  print(key, r['stress']['decision_7.5'],r['metrics']['tail_mm'])
print('retreated',v['cohorts']['retreated'])
from hardware_v3.coast import return_clock as clock
clock.run()
summary=json.loads((clock.ROOT/"return_move.json").read_bytes())["summary"]
for key,r in summary.items():
 for side,m in r.items():
  print(key,side,{n:[q['trial'],q['net'],q['before_contact'],q['back_by_end']] for n,q in m.items() if n not in ['b15','a15']})
