"""CPU-only G15 registry. Training files, decisions and raw physics are separately checked."""
from strategy_v2.g12_plan import (ROOT,OUT as G12,digest,read,save,checked,design as previous,
    N,RIVALS_,SHAPE,ARMS,LAYOUTS,RECORD,END,EXTRA,FT,BOOT_N,BOOT,BASE as OLD_BASE)
from strategy_v2.g15_live import OUT

BASE=30_710_000
DR=30_719_003
SEEDS={tag:BASE for tag in ("main_A","main_B","random_A","random_B")}
NAMES=("ppo","repeat","vision","keep","extra")
LOCKED=("g15_plan.py","g15_audit.py","g15_run.py","g15_gpu.py","g15_report.py","g15_check.py",
        "g12_report.py","g12_audit.py","g12_gpu.py","g11_report.py","g10_data.py",
        "g9_gpu.py","g9_design.py","mini_geometry.py","results/g11_audit/mirror.py")


def verify_fit():
    main=read(OUT/"fit.json")
    ext=read(OUT/"extra.json")
    cfg=read(OUT/"training.json")
    aux=read(OUT/"explore.json")
    checked(main["training"]==digest(OUT/"training.json") and main["oof"]==digest(OUT/"oof.npz"),"Training manifest")
    checked(ext["plan"]==digest(OUT/"explore.json") and aux["primary"]==digest(OUT/"fit.json"),"Secondary plan")
    checked(ext["weights"]==digest(OUT/"extra.npz") and ext["oof"]==digest(OUT/"extra_oof.npz"),"Secondary fit")
    for f,h in {**cfg["code"],**aux["code"]}.items():
        checked(digest(ROOT/f)==h,"Edited training file "+f)
    for f,h in {**cfg["camera"],**main["weights"]}.items():
        checked(digest(OUT.parent/f)==h,"Edited weight "+f)
    for f,h in cfg["data"].items():
        checked(digest(OUT.parent/(f+".json"))==h,"Archive manifest "+f)
    return main,ext


def lock():
    train,explore=verify_fit()
    old=previous()
    checked(old==read(G12/"verified.json")["data"]["plan.json"],"Different physics")
    prior=read(OUT.parent/"g13"/"plan.json")
    test=set(range(BASE,BASE+LAYOUTS))
    checked(test.isdisjoint(train["layouts"]),"Training overlap")
    checked(test.isdisjoint(read(OUT.parent/"g11"/"fit.json")["boards"]),"G9 overlap")
    for x in prior["seeds"].values():
        checked(test.isdisjoint(range(x,x+LAYOUTS)),"G13 overlap")
    checked(len(train["layouts"])==144 and list(ARMS)==["ppo","repeat","race","late"],"Unexpected archive")
    paths={n:digest(ROOT/n) for n in LOCKED}
    spec=dict(seeds=SEEDS,layouts=LAYOUTS,rivals=list(RIVALS_),arms=list(ARMS),dr=DR,n=N,physics=old,
        sources=paths,fit=digest(OUT/"fit.json"),extra=digest(OUT/"extra.json"),
        choices=[train["selected"],explore["selected"]],split="G11 and G12 development, G13 completely excluded, fresh G15.",
        arms_note="Pure PPO, second PPO, legal fastest t20 and t24 rollouts at true shared snapshots before any override. G11 vision and both learned strategies use identical pre-action windows. Declined t20 returns to PPO and may ask unchanged G11 at t24. No second intervention. t24 is absent from t20 predictors.",
        estimand="All-start paired pure wins by first score within 60s. Primary keep-vs-vision. keep can decline a G11 t20 request only. Pass inherits same baseline. Also report both vs PPO, and substituting repeat for PPO on affected starts. Any own simulated foul flag is one risk. 48 clusters; 40 outcomes per cluster, full color and mirror pairing, both domains with shared board.",
        secondary="extra (broader coverage) vs vision, PPO and repeat. Selected after negative first training screen. No substitution of secondary as primary. Role, domain, opponent, timing, alternative controls and action strata descriptive.",
        strong="Five unaltered G12 rivals. raid and buzzer grouped for stress, chosen using earlier G12 PPO performance only.",
        exclusion="If any branch fails health discard its entire base board including both physics, orientations, all opponents and colors. Do not retune. 16,384 paired percentile bootstrap draws of complete layouts.",
        review="Shadow only. For review require primary and PPO contrasts lower 95% bounds >0, all 48 layouts, favorable signs for each color, mirror, domain and raid+buzzer combined vs both vision and PPO, no increase in risk vs either, nonnegative against repeat-based references. No automatic deployment.")
    save(OUT/"plan.json",spec)
    return digest(OUT/"plan.json")
