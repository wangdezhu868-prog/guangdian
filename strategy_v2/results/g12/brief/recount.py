"""Independent offline recount of G12. Standard library only, no original project needed."""
import csv
from pathlib import Path
from hashlib import sha256
import json
from collections import Counter

root=Path(__file__).resolve().parents[1]


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


if __name__=="__main__":
    hashes=root/"SHA256.json"
    if hashes.exists():
        for name,value in json.loads(hashes.read_text("utf8")).items():
            require(sha256((root/name).read_bytes()).hexdigest()==value,name)
    with (root/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    report=json.loads((root/"report.json").read_text("utf8"))["comparisons"]
    require(len({(s["board"],s["domain"],s["variant"],s["side"],s["opponent"]) for s in rows})==len(rows)==1920,"Pairs")
    require(set(Counter(r["board"] for r in rows).values())=={40},"Seed clustering")
    for k in ("ppo","repeat","vision","fused","vision100","fused100"):
        counts=Counter(r[k+"_outcome"] for r in rows)
        observed=[counts[e] for e in ("win","loss","both","unscored")]
        require(observed==report[k]["all"]["outcomes"],k)
        require(sum(int(r[k+"_risk"]) for r in rows)==report[k]["all"]["risk"][1],"Risk")
        print(k,observed)
    for r in rows:
        expected=r["vision_arm"]=="race" and float(r["gap_mm"])<100.
        require((r["vision100_arm"]=="race")==expected,"3.00s screening")
    print("G12 offline recount passed")
