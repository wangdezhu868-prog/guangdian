"""Shared contract. Simulation jobs are split by whole boards, never by seat."""
from pathlib import Path
import hashlib

BASE = Path(__file__).resolve().parent
ROLES = ("ppo","br2","br3","raid")
TRAIN = 177_000_000
HOLDOUT = {"random":185_000_000, "brake80":187_000_000}
RERACK = 500_000
# 64 independent boards × four peers × two seats per domain.
BOARDS = 64
BUDGET = .30
ACTIONS = (12,13,14,15)
SEED = 314159

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def layout(start,count,peers=ROLES):
    return [(start+j,peer,s) for peer in peers for j in range(count) for s in (0,1)]


def signature():
    paths=[BASE/x for x in ("__init__.py","train.py","simulation.py","options.py","actor.py")]
    paths.extend(BASE.parent/"planner"/x for x in ("__init__.py","lookup.py","plate_bank.json"))
    return {p.relative_to(BASE.parent).as_posix():digest(p) for p in paths}
