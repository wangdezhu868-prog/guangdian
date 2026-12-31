from rival_vision import lane_scan as d
for key,info,z in d.corpus():
 opts=d.evaluate(z)
 if key.startswith("phase/8130000_415_continue_watch_fixed_nominal_host"):
  print("fix",z["trace"]["rows"][2]["observation"]["fix"])
  print("car",z["trace"]["rows"][7]["policy_execution"]["route_input"]["car_v2"])
  print(z["samples"][7]["cmd"])
  print(z["packets"][0].keys())
 if 'inner' in opts:
  r=opts['inner']
  if info["arm"]=="return" or info["mode"] in ("host","room","mcu"):print(key.replace("_watch_fixed",""),r["now"],r["skill"],r["drift"],r["peak"],opts.get("inner_twice",{}).get("now"))
from hardware_v3.coast.return_clock import run
report=run()
for wait,r in report['summaries'].items():
 a=r["all"]
 print(wait,[a["clocks"][k]["full_pairs"]["release"] for k in ("pose","one","two")],a["interceptions"],r["vs_zero"]["two"])
r=report["summaries"]["0"]
print("zero",r['all']["clocks"]["two"], {k:v['clocks']['two']['full_pairs'] for k,v in r["strata"].items()})
