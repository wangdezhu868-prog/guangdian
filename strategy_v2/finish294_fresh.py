"""Extra gold-only sensitivity experiment. Freeze prior regular outcomes and all policies."""
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
OLD=ROOT/"results/finish294/deployment"
HERE=OLD/"extra_gold"
PLAN=HERE/"plan.json"
SETS={"fixed":(55310000,False,48),"noise":(55320000,True,48)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text("utf8"))
def protocol():
    return dict(code=sha(Path(__file__)),seeds={k:v[0]+800000 for k,v in SETS.items()},layouts=48,
        inputs=sha(OLD/"evidence.npz"),summary=sha(OLD/"summary.json"),seal=sha(OLD/"seal.json"),
        tools={k:sha(ROOT/(k+".py")) for k in ("shift294_trial","strategy_trials","finish294_recheck","finish294_extra")},
        policy="Shared original PPO gold in each exact domain x role x color stratum. Two fresh boards for each of the 24 regular boards, offsets 0 and 24. Keep original 764 matched games. Reuse the entire pool separately for a uniform expectation. Repeat full gold batches once. Require valid and identical reruns. Conditioning on a fixed pool excludes its uncertainty. No new regular games or revised promotion gate.")
def work(key):
    if protocol()!=read(PLAN):raise ValueError("plan mismatch")
    from strategy_v2 import shift294_trial as base
    from strategy_v2.finish294_trial import seal,SEAL
    ROLES=base.ROLES
    from strategy_v2.finish294_trial import bound
    tag,rep=key.split("-")
    assert rep in ("first","again") and tag in SETS
    assert read(SEAL)==seal() and list(ROLES[:8])==read(OLD/"plan.json")["roles"][:8]
    with bound(),patch.multiple(base,OUT=HERE/rep,SETS=SETS):
        path=HERE/rep/tag/"gold.json"
        if path.exists():
            assert sha(path.with_suffix(".npz"))==read(path)["data_sha"]
            return
        base.worker("gold",tag)
def main():
    HERE.mkdir(exist_ok=True)
    if not PLAN.exists():PLAN.write_text(json.dumps(protocol(),indent=2),"utf8")
    assert protocol()==read(PLAN)
    if len(sys.argv)>1:work(sys.argv[1]);return
    for tag in SETS:
        for rep in ("first","again"):
            subprocess.run([sys.executable,"-B","-m","strategy_v2.finish294_fresh",tag+"-"+rep],check=True)
if __name__=="__main__":main()
