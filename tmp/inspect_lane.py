from rival_vision.lane_open import *
from pathlib import Path
import gzip,json
for pattern in ["phase/matches/*_nominal_host.json.gz","edge/matches/room_*8240006_415*","edge/matches/brake_*8240006_415*"]:
 for path in sorted(Path("rival_vision/results").glob(pattern)):
  z=json.loads(gzip.decompress(path.read_bytes()))
  print(path.stem, list(observations(z))[:2])
for p in ["phase/diagnostic_8130000.json","edge/matches/finished.json","edge/flip/summary.json","edge/stop/summary.json"]:
 d=json.loads((Path("rival_vision/results")/p).read_bytes()); print(p,list(d),str(d.get('files',''))[:190])
