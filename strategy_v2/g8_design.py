"""Frozen collection design. No training or simulation in this module."""
from strategy_v2.g6_data import ROOT,read,save,digest,checked
from strategy_v2.g7_options import FEATURES
FORK=20
RECORD=12
END=46
HISTORY=(12,16,20)
NAMES=("ppo","repeat","race","hold")

OUT=ROOT/"results"/"g8"
SEEDS={"train_main":19800000,"train_dr":19810000,"test_main":19820000,"test_dr":19830000}
DR=19893051
RIVALS_=["ppo","br2","br3","raid","buzzer"]
LAYOUTS=48
N=2*LAYOUTS*len(RIVALS_)
SHAPE=(len(RIVALS_),LAYOUTS,2)


def plan():
    OUT.mkdir(exist_ok=True)
    old=read(ROOT/"results"/"g6"/"trial"/"plan.json")["sha256"]
    for key,h in old.items():
        checked(digest(ROOT.parent/key)==h,"G6 reference changed "+key)
    files=("g8_gpu.py","g7_options.py","g8_design.py","mini_geometry.py","mini_kernels.py")
    old["hardware_v3/contact_fit/width.py"]=digest(ROOT.parent/"hardware_v3/contact_fit/width.py")
    old.update({"strategy_v2/"+s:digest(ROOT/s) for s in files})
    cfg=dict(seeds=SEEDS,dr_seed=DR,layouts_per_domain=LAYOUTS,opponents=RIVALS_,arms=list(NAMES),
          order="arm, opponent, layout, candidate red then white. Commands and executed skills: own, rival.",
          fork=FORK,history=list(HISTORY),record=list(range(RECORD,END+1)),features=list(FEATURES),
          setup="294 mm both square bodies. Camera only, shared localization. First goal. Same-state branch.",
          primary="Pure wins vs PPO. Keep complete groups across both colors and all arms. Non-interventions carry PPO.",
          baseline="PPO and PPO repeat. Also report race and hold individually. No default changes.",
          actions="3.00s fastest ETA among legal skills 0,2,10 once, or suppress voluntary PPO switches for 1.20s while keeping forced fallback and safety.",
          sensors="Only own visible tracks, local features and own planner pre-fork. Simulator contact records and displacement labels held separately.",
          selection="Board grouped OOF train gains vs average of PPO and replay. No held-out model selection.",
          sha256=old)
    save(OUT/"plan.json",cfg)
    return digest(OUT/"plan.json")


if __name__=="__main__":
    print(plan())
