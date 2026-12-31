from strategy_v2 import mini_lane_score as r, mini_lane as p
import csv
from collections import Counter
d=r.DEST
m=r.read(d/"protocol.json")
for f,h in m["sha256"].items():
    if f.startswith(("strategy_v2/","rival_vision/","vision/")):
        assert r.digest(r.ROOT.parent/f)==h,f
for domain,s in list(p.batches())[:5]:
    path=d/f"{domain}_{s}.csv"
    meta=r.read(path.with_suffix(".json"))
    assert r.digest(path)==meta["sha256"]
    with path.open(encoding="utf8",newline="") as f:
        rows=[r.parse(z) for z in csv.DictReader(f)]
    print(path.name,len(rows),Counter(z["health"] for z in rows),flush=True)
    for j,obs in enumerate(meta["observations"]):
        r.validate_pair(dict(zip(p.ARMS,rows[j::len(p.keys(s))],strict=True)),obs)
print("OK")
