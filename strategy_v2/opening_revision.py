"""Verify the pre-run record and the one dtype correction made after first launch."""
from hashlib import sha256
import json
from pathlib import Path
def verify(lock,actual):
    expected=json.loads(lock.read_text("utf8"))
    if expected==actual:
        assert sha256((Path(__file__).parent/"opening_trial.py").read_bytes()).hexdigest()==expected["source"]
        return
    recorded=json.loads((lock.parent/"erratum.json").read_text("utf8"))
    old=(lock.parent/"original.py.txt").read_bytes()
    fixed=old.replace(b"(self.arm==3).long()",b"(self.arm==3).int()").replace(
        b"assert read(LOCK)==protocol()",b"from strategy_v2.opening_revision import verify\n    verify(LOCK,protocol())")
    assert sha256(old).hexdigest()==expected["source"]==recorded["before"]
    assert sha256(fixed).hexdigest()==actual["source"]==recorded["after"]
    assert (Path(__file__).parent/"opening_trial.py").read_bytes()==fixed
    assert dict(expected,source=recorded["after"])==actual
