"""Run the dynamic guard experiments in a fresh directory, using the active CUDA venv."""
import argparse
from pathlib import Path
import subprocess
import sys

CASES = {
    "train": "--seed 9520000 --layouts 32 --opponents buzzer br3 ppo raid",
    "train_dr": "--seed 9540000 --layouts 32 --opponents buzzer br3 ppo raid --dr",
    "select": "--seed 9560000 --layouts 16 --opponents buzzer br3 ppo raid",
    "select_dr": "--seed 9580000 --layouts 16 --opponents buzzer br3 ppo raid --dr",
    "test": "--seed 9610000 --layouts 32 --opponents buzzer br3 ppo raid",
    "test_dr": "--seed 9630000 --layouts 32 --opponents buzzer br3 ppo raid --dr",
    "transfer": "--seed 9660000 --layouts 24 --opponents br2 shadow mirror defender",
    "audit": "--seed 9710000 --layouts 16 --opponents buzzer br3 ppo raid br2 shadow mirror defender",
    "audit_dr": "--seed 9730000 --layouts 16 --opponents buzzer br3 ppo raid br2 shadow mirror defender --dr",
}


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Choose a new directory so the frozen results remain intact")
    def call(module, *args):
        subprocess.run([sys.executable, "-u", "-m", "strategy_v2." + module, *args], check=True)
    for name, config in CASES.items():
        call("strategy_trials", "--gold", "--arms", "ppo", "--out", root / (name + "_gold"),
             *config.split())
        if name.startswith("audit"):
            call("exit_audit", "--out", root / name)
        else:
            call("exit_rollout", "--out", root / name, *config.split())
        stage = {"train_dr": "fit", "select_dr": "select", "transfer": "test"}.get(name)
        if stage:
            call("exit_decide", stage, "--root", root)
    call("exit_trail", "--root", root)
    for name, config in (("standard", "--seed 9810000 --layouts 16 --opponents buzzer br3 ppo raid br2 shadow mirror defender"),
                         ("perturbed", "--seed 9830000 --layouts 16 --opponents buzzer br3 ppo raid br2 shadow mirror defender --dr")):
        call("strategy_trials", "--gold", "--arms", "ppo", "--out", root / "trail" / (name + "_gold"),
             *config.split())
        call("exit_audit", "--out", root / "trail" / name)
    call("exit_report", "--root", root)
    call("package_portable", "--guard-dir", root, "--out", root / "dynamic_guard_portable.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
