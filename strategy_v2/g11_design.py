"""G11 separate blind sample. No GPU imports here."""
from strategy_v2.g9_data import ROOT,save,digest,read,checked,source_hashes
from strategy_v2.g9_design import N,SHAPE,LAYOUTS,RIVALS_,FORK,RECORD,END

OUT=ROOT/"results"/"g11"
SEEDS={"main":23_570_000,"random":23_580_000}
DR=23_990_003
ARMS=("ppo","repeat","race","late")
FT=FORK-RECORD


def design():
    OUT.mkdir(exist_ok=True)
    old=read(ROOT/"results"/"g9"/"plan.json")
    for file,h in old["sha256"].items():
        checked(digest(ROOT.parent/file)==h,"Changed simulator "+file)
    files=("g11_gpu.py","g11_design.py","g9_gpu.py","g9_data.py","g10_inputs.py","g10_live.py","g10_lane.py",
           "g10_window.py","g8_inputs.py","g8_live.py","g9_inputs.py","g8_score.py","g3_report.py")
    record=dict(seeds=SEEDS,random_seed=DR,layouts=LAYOUTS,opponents=RIVALS_,arms=list(ARMS),
       simulator=old["sha256"],code={k:digest(ROOT/k) for k in files},prior=digest(ROOT/"results"/"g10"/"report.json"),
       settings="294mm square cars, fixed yaw, shared positioning, camera opponents. Early at 3.00, late at 3.60 then normal PPO. First goal before 60 seconds.",
       training="Only preexisting G9 archive. Two-stage fitted continuation: OOF predicted late vs wait. Fit early advantage relative to that option. Fixed threshold +.08, subtract .10 times own risk change. Legal actions only, do not switch if the selected G10 detector says we currently touch our color.",
       estimator="sklearn ExtraTreesRegressor via g8_fit.fitting forest, 128 trees depth6 min15, seed7121. Four OOF folds layout mod4 on both G9 domains/splits. G10 five-frame contact scores and rival forecasts, current route planner, camera motion and delayed bits. No G11 tuning.",
       primary="Frozen full model on G11 new boards vs first PPO. Paired pure wins on complete 4-arm x both color sets including no requests. Cluster bootstrap layouts within domain, 8192 draws. Require lower>0, positive both domains, no raw flag increase and no reversal vs repeat.",
       secondary="Vision ablation, no rival-specific features ablation, ungated, early-only, always early and late, G8 and repeat. Score opponent first new contact side and G10 diagnostics on PPO history. No test selection.")
    save(OUT/"plan.json",record)
    return digest(OUT/"plan.json")
