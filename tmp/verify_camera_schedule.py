import json
from rival_vision import phase_stress as a,phase_delay as b
root = a.run.ROOT
for seed in (None,8130000):
 target=root/('stress.json' if seed is None else f'stress_{seed}.json')
 report=a.compute(root,seed)
 if not target.exists():
  a.p.c.write(target,report,False)
 a.check(json.loads(target.read_bytes())==report,'changed GPU result')
 print('verified stress',seed,report['trajectories'],report['cpu_checks'],report['max_diff'],flush=True)
path=root/'delay.json'
obj=b.execute(root)
if not path.exists():
 a.p.c.write(path,obj,False)
a.check(json.loads(path.read_bytes())==obj,'changed neutral result')
print('dwell',obj['trajectories'],obj['cpu_checks'],flush=True)
