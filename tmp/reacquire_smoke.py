from rival_vision import cross_probe as a
from pathlib import Path
import time
with a.c.closed_loop.models() as root:
 for arm in a.ARMS:
    start=time.monotonic()
    data=a.record(root,726161,475,"return",arm,"fixed")
    world,vehicle,calls=a.replay(data)
    print(arm,round(time.monotonic()-start,2),data["end_reason"],[q["now_ms"] for q in calls if q["new_fix"]],vehicle.xy,"extras",len(data["extra"]),[p['state']['hits'] for p in data["paired"]],flush=True)
    if arm=="burst": a.c.write(Path("tmp/probe_burst.json"),data,True)
