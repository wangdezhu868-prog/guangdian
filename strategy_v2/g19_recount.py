"""Preserve the sealed evaluator. Supply its missing pathlib.Path name only.
With no arguments recompute scores from the checked per-board results.
Pass fixed noise to recheck full local raw simulations too.
"""
from pathlib import Path
from runpy import run_module
from strategy_v2.g19_live import seal,SEAL,sha,read,ROOT
if __name__=="__main__":
    seal()
    assert sha(ROOT/"g19_eval.py")==read(SEAL)["files"]["g19_eval.py"]
    run_module("strategy_v2.g19_eval",init_globals={"Path":Path},run_name="__main__")
