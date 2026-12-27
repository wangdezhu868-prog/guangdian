"""Forecast-only study on the held G13 boards. Freeze before using those records."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/g14"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text("utf8"))
def plan():
    return dict(inputs={s:sha(ROOT/s) for s in ("g14_design.py","g8_inputs.py","g10_inputs.py","g7_options.py","results/g11/plan.json","results/g12/plan.json","results/g13/plan.json")},
      training="G11 and G12 baseline PPO arm 0 only, active and healthy. Cluster split board mod 5 == 0 for validation. Fit GRU 64 length 8 on causal G10 features at ticks 20..28 inclusive. Two fixed init seeds 309 and 510, max 24 epochs. Min validation objective. No G13 updates.",
      labels="Opponent individual win before timeout, own individual win, unresolved. Second task t+4 and t+8 commanded direction including ended, normalized for side.",
      primary="G13 PPO arm 0, t=28 before own command. Opponent individual win Brier score vs constant training risk, AUC. Report direction accuracy on active future rows and ended separately. Add ExtraTrees using the same inputs as comparator. Cluster at base layout across A/B, red/white and both domains. Secondary transfer to vision arm 0, same G13 boards.",
      caution="Forecast task only. G13 aggregated results may be available during the study. No promotion, no threshold search, no action selected from test predictions.")
if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"plan.json").open("x",encoding="utf8") as f:json.dump(plan(),f,indent=2)
    print(sha(OUT/"plan.json"))
