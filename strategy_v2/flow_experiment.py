"""Reproduce multimodal training, validation, holdout matches, viewer and release."""
import argparse
from pathlib import Path
import subprocess
import sys
import json
from strategy_v2.flow_arena import RIVALS,TRAIN

CASES={"select":(11110000,8),"select_dr":(11120000,8),"test":(11210000,16),"test_dr":(11220000,16)}


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    if any(root.iterdir()):
        raise FileExistsError("Use a new directory to retain prior results")
    def call(module,*args):
        subprocess.run([sys.executable,"-u","-m","strategy_v2."+module,*args],check=True)
    call("flow_arena",*TRAIN,"--root",root)
    call("flow_net","--root",root)
    for name,(seed,count) in CASES.items():
        call("strategy_trials","--gold","--arms","ppo","--out",root/(name+"_gold"),"--layouts",str(count),
             "--opponents",*RIVALS,"--seed",str(seed),*(["--dr"] if name.endswith("_dr") else []))
        selected=[]
        if name.startswith("test"):
            selected=["--profiles",json.loads((root/"selection.json").read_text("utf8"))["candidate"]]
        call("flow_eval",name,"--root",root,*selected)
        if name=="select_dr":
            call("flow_review","freeze","--root",root)
    call("flow_review","report","--root",root)
    call("flow_assess","--root",root)
    for name,seed in (("probe",11310000),("probe_dr",11320000)):
        call("strategy_trials","--gold","--arms","ppo","--out",root/(name+"_gold"),"--layouts","6",
             "--opponents",*RIVALS,"--seed",str(seed),*(["--dr"] if name.endswith("_dr") else []))
    call("flow_probe_eval","--root",root)
    call("flow_probe_review","--root",root)
    call("flow_package","--root",root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    run(p.parse_args().root)
