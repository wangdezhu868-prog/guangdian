"""Frozen G12 protocol. CPU-only imports."""
import numpy as np
from strategy_v2.g11_design import N,SHAPE,RIVALS_,LAYOUTS,FORK,FT,RECORD,END,ARMS,checked,save,read,digest,ROOT
from strategy_v2.g11_report import verify,decisions
from strategy_v2.g11_policy import pick
from strategy_v2.g8_inputs import FIELDS

OUT=ROOT/"results"/"g12"
BASE=28_710_000
SEEDS={s:BASE for s in ("main_A","main_B","random_A","random_B")}
DR=28_719_003
GATE_MM=100.
BOOT=240129
BOOT_N=16384
EXTRA=tuple(range(48,101,2))
MODES=("vision","fused")


def screen(gap,z):
    early,late=pick(z["adv"],z["legal"],z["held"]).T
    gap=np.asarray(gap)
    checked(gap.shape==early.shape and np.isfinite(gap).all(),"Invalid gap")
    return np.where(early&(gap<GATE_MM),2,np.where(late,3,0))


def select(d):
    checked(FIELDS[33]=="other_gap","Camera encoding")
    gap=d["hist"][:,0,-1,33]
    out={}
    for mode in MODES:
        z=decisions(d,mode)
        out[mode]=z["action"]
        out[mode+"100"]=screen(gap,z)
    return out


def design():
    verify()
    OUT.mkdir(exist_ok=True)
    old=OUT.parent/"g11"
    prior=read(old/"plan.json")
    trained=read(old/"fit.json")
    seeds=set(range(BASE,BASE+LAYOUTS))
    checked(seeds.isdisjoint(trained["boards"]),"Old training boards")
    for s in prior["seeds"].values():
        checked(seeds.isdisjoint(range(s,s+LAYOUTS)),"Prior evaluation")
    files=("g12_gpu.py","g12_plan.py","g11_gpu.py","g11_report.py","g11_data.py","g11_policy.py",
           "g9_gpu.py","g9_data.py","g10_data.py","g8_inputs.py","mini_geometry.py","exit_rollout.py",
           "results/g11_audit/NEXT.md","results/g11_audit/mirror.py")
    plan=dict(seeds=SEEDS,dr=DR,arms=list(ARMS),rivals=list(RIVALS_),starts_per_batch=N,layouts=LAYOUTS,
       previous=digest(old/"plan.json"),weights=digest(old/"fit.json"),training=digest(old/"training.json"),
       sources={f:digest(ROOT/f) for f in files},extra_ticks=list(EXTRA),
       bootstrap=dict(seed=BOOT,draws=BOOT_N,units="Unique 48 layout seeds. Both domains, both transforms, five rivals, both roles jointly. Paired percentile interval 2.5..97.5."),
       primary="vision100 vs first PPO. At 3.00 s approve G11 vision early only if other_gap < 100 mm. Else follow PPO and reconsider G11 vision late at 3.60. Once only. No change to presets. 60 s pure wins over all starts, carry original PPO if no switch. Risk indicator any own foul flag.",
       comparisons="G11 vision, fused, fused100, unconditional PPO repeat, paired repeat only on requests. Splits by domain, transform, color, opponent, mirror paired strata. Timing is descriptive.",
       mirror="Same seed. B from A after reset before observation, (3-x,2-y,3-color), retain piece order and values. Candidate red 0 then white 1. Both use 294 mm fixed yaw, camera opponent and shared localization.",
       exclusion="Require all four arms, domains, transforms, opponents and roles healthy for each retained base seed. No release unless all 48 seeds complete.",
       eligibility="No automatic deployment. Require lower 95% bound >0, positive in both domains, colors and transforms, no increase in any-flag count overall, no reversal vs PPO repeat on requests.")
    save(OUT/"plan.json",plan)
    return digest(OUT/"plan.json")
