"""Frozen two-base intervention study. No simulator imports."""
from strategy_v2.g12_plan import (ROOT,BASE as PRIOR,OUT as G12,N,LAYOUTS,RIVALS_,SHAPE,END,EXTRA,RECORD,
                  BOOT,BOOT_N,checked,read,save,digest,design as g12_design)
from strategy_v2.g13_policy import FORK,SKILL,SIGNALS

OUT=ROOT/"results"/"g13"
FT=FORK-RECORD
BASE=29_710_000
SEEDS={s:BASE for s in ("main_A","main_B","random_A","random_B")}
DR=29_719_003
BASES=("ppo","vision")
ARMS=("baseline","repeat","spoil")


def folder(base):
    checked(base in BASES,"Unknown G13 base")
    return OUT/base


def design():
    OUT.mkdir(exist_ok=True)
    plan=g12_design()
    previous=read(G12/"verified.json")
    checked(plan==previous["data"]["plan.json"],"Previous G12 protocol changed")
    current=set(range(BASE,BASE+LAYOUTS))
    checked(current.isdisjoint(range(PRIOR,PRIOR+LAYOUTS)),"G12 collision")
    checked(current.isdisjoint(read(G12.parent/"g11"/"fit.json")["boards"]),"Development overlap")
    for s in read(G12.parent/"g11"/"plan.json")["seeds"].values():
        checked(current.isdisjoint(range(s,s+LAYOUTS)),"G11 collision")
    source=read(G12/"brief"/"prior.json")
    checked(source["source"]==digest(G12/"brief"/"prior.py") and
            source["skill"]==digest(ROOT/"skills.py"),"G12 pilot mismatch")
    locked=("g13_plan.py","g13_policy.py","g13_gpu.py","g13_audit.py","g13_report.py","g13_check.py",
            "g13_run.py","g13_preflight.py","g12_audit.py","g12_report.py","g9_gpu.py","g11_policy.py","exit_rollout.py",
            "results/g12/brief/prior.json","results/g11_audit/mirror.py","g13_portable.py",
            "portable/skills.py","portable/obs_builder.py","portable/belief.py")
    protocol=dict(seeds=SEEDS,domains=["main","random"],bases=list(BASES),dr=DR,starts=N,
        layouts=LAYOUTS,opponents=list(RIVALS_),arms=list(ARMS),decision_tick=FORK,skill=SKILL,inputs=list(SIGNALS),
        scheme="A/B x same 48 base boards in both domains x 5 opponents x 2 roles. 294 mm square, fixed heading, shared localization and camera rival. G12 reset and first-goal rules.",
        primary="Pure PPO. At 4.20s, intervene once if live, observed rival leads nearest own-color disk distance to scoring rectangle by >100mm, the frozen G12 geometry warning is present, skill11 feasible in best_aff AND policy mask, neither active nor already proposed. Reuse existing route and executor. Next tick restore normal policy. Compare pure wins by 60 s to FIRST baseline, with unchanged starts inheriting that result.",
        secondary="Separate run with G11 visual prefix, no G12 veto: t20 OR t24 reroute at most once before fork. Exact same 4.20s test within its own baseline. Never use a secondary result as the primary.",
        estimand="Paired pure-win change across ALL starts. Also check reference repeat on requests and raw branch drift. Any own simulation foul flag counts once per game. Report A/B, colors, physics, opponent and rotated A-red/B-white and B-red/A-white contrasts.",
        inference=dict(cluster="Complete base seed across both domains, both orientations, every role/rival and all 3 arms. Exclude entire seed if incomplete.",seed=BOOT,draws=BOOT_N,quantile=[.025,.975]),
        eligibility="Primary only, no auto deployment. 48 complete seeds, paired 95% lower >0, positive standard, randomized, red, white, A and B gains, no increase in total flagged games and nonnegative versus repeat where requested.",
        simulator=plan,files={f:digest(ROOT/f) for f in locked})
    save(OUT/"plan.json",protocol)
    return digest(OUT/"plan.json")
