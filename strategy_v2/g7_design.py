"""Frozen collection design. No training or simulation in this module."""
from strategy_v2.g6_data import ROOT,read,save,digest,checked
from strategy_v2.g7_options import FORK,HISTORY,RECORD,END,NAMES,FEATURES

OUT=ROOT/"results"/"g7"
SEEDS={"train_main":19700000,"train_dr":19710000,"test_main":19720000,"test_dr":19730000}
DR=19793051
RIVALS_=["ppo","br2","br3","raid","buzzer"]
LAYOUTS=48
N=2*LAYOUTS*len(RIVALS_)
SHAPE=(len(RIVALS_),LAYOUTS,2)


def plan():
    OUT.mkdir(exist_ok=True)
    old=read(ROOT/"results"/"g6"/"trial"/"plan.json")["sha256"]
    for key,h in old.items():
        checked(digest(ROOT.parent/key)==h,"G6 reference changed "+key)
    files=("g7_gpu.py","g7_options.py","g7_design.py","mini_geometry.py","mini_kernels.py")
    old["hardware_v3/contact_fit/width.py"]=digest(ROOT.parent/"hardware_v3/contact_fit/width.py")
    old.update({"strategy_v2/"+s:digest(ROOT/s) for s in files})
    cfg=dict(seeds=SEEDS,dr_seed=DR,layouts_per_domain=LAYOUTS,opponents=RIVALS_,arms=list(NAMES),
          order="arm, opponent, layout, candidate red then white. Commands and executed skills: own, rival.",
          fork=FORK,history=list(HISTORY),record=list(range(RECORD,END+1)),features=list(FEATURES),
          setup="294 mm both square bodies. Camera only, shared localization. First goal. Same-state branch.",
          primary="Pure wins vs PPO. Keep complete groups across both colors and all arms. Non-interventions carry PPO.",
          baseline="PPO and PPO repeat. Also report escape and relane individually. No default changes.",
          selection="Training layouts only: four-fold OOF ridge or ExtraTrees paired win difference. Threshold via OOF. Freeze before reading held-out outcomes.",
          response="Predict command changes, train only from local 3.90, 4.50 and 5.10 s; target is opponent command at 5.40, 5.70, 6.00, 6.30 s. Report no-action drift.",
          sha256=old)
    save(OUT/"plan.json",cfg)
    return digest(OUT/"plan.json")


if __name__=="__main__":
    print(plan())
