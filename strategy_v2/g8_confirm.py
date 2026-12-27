"""Post-freeze independent confirmation protocol. Does not load the first holdout."""
from strategy_v2.g8_design import OUT,ROOT,plan,digest,read,save,checked

CONF=OUT/"confirm"
SEEDS={"fresh_main":19840000,"fresh_dr":19850000}
ARMS=("ppo","model","repeat")


def protocol():
    CONF.mkdir(exist_ok=True)
    p=plan()
    fit=read(OUT/"fit.json")
    checked(fit["spec"]==digest(OUT/"selection_v2.json"),"Fit changed")
    for name,h in fit["hashes"].items():
        checked(digest(OUT/name)==h,"Weights changed")
    files=("g8_confirm.py","g8_confirm_gpu.py","g8_live.py","g8_inputs.py")
    save(CONF/"plan.json",dict(arms=list(ARMS),seeds=SEEDS,base=p,training=digest(OUT/"fit.json"),
        decision=fit["selected"],order="Same as base but only PPO, frozen model as live branch, and repeat. DR reverses order.",
        primary="Pure wins vs first PPO, nonrequests carry PPO. Also report full unmodified suffix and repeated PPO drift.",
        hashes={k:digest(ROOT/k) for k in files}))
    return digest(CONF/"plan.json")
