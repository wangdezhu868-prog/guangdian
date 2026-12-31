"""Cross-entropy search of an on-device robot controller, with paired blind matches.

Run from the project root in win_lab/gpu_physics_env. Candidate generation, game
physics, observations, action selection, scoring, rankings, elite updates and
bootstrap calculations run on CUDA. Python dispatches kernels and serializes
completed batches; a completed run can be resumed using its original arguments.

Algorithm reference: facebookresearch/mbrl-lib, MIT, mbrl/planning/trajectory_opt.py,
CEMOptimizer (clipped Gaussian, elite selection and momentum updates).
https://github.com/facebookresearch/mbrl-lib/blob/main/mbrl/planning/trajectory_opt.py
The kernels below implement the estimate separately for each controller template.
"""
import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import warp as wp


K = 12
FAMILIES = ("adaptive_balanced", "adaptive_press", "adaptive_guard", "adaptive_boundary")
FULL_FAMILIES = FAMILIES + ("adaptive_clock","adaptive_cautious","adaptive_burst","adaptive_denial",
                 "adaptive_scout","adaptive_value","adaptive_recover","adaptive_mix",
                 "switch_raid_return","switch_lead_lock","switch_split_score","switch_gate_race")
KNOWN = ("direct", "poach", "intercept", "sweep")
HELD = ("scatter", "stage", "guard", "raid")
FIXED = KNOWN + HELD
SEEDS = {"train": 28100, "selection": 29300, "blind": 30700}
DEVICE = "cuda:0"
BOOT = 2048
# Terminal rows also contain regulation history for the candidate and its opponent.
BASE_COLS = ("valid", "winner", "reg_red", "reg_white", "did_gold", "gold_winner",
             "reg_health", "gold_health", "reg_resets", "gold_resets", "reg_physics_ticks",
             "gold_physics_ticks", "candidate_switches", "opponent_switches", "candidate_commits",
             "opponent_commits")
EXPERT_COLS = ("candidate_expert_switches","opponent_expert_switches")
NCOLS = len(BASE_COLS) + 24 + len(EXPERT_COLS)
STAT_COLS = ("scheduled", "valid", "wins", "losses", "pending_mass", "invalid",
             "points", "paired_valid_games", "paired_points", "overtimes")


@dataclass(frozen=True)
class Design:
    pop: int
    generations: int
    train_layouts: int
    shortlist_per_generation: int
    selection_layouts: int
    blind_layouts: int


PRESETS = {"quick": Design(12, 2, 1, 2, 1, 2), "full": Design(48, 4, 3, 3, 6, 12)}


@wp.kernel(enable_backward=False)
def _population(ids: wp.array(dtype=int), weights: wp.array2d(dtype=float),
                families: wp.array(dtype=int), mean: wp.array2d(dtype=float),
                sigma: wp.array2d(dtype=float), seed: int, first: int):
    c, d = wp.tid()
    f = c % families.shape[0]
    if d == 0:
        ids[c] = families[f]
    rng = wp.rand_init(seed, c * 12 + d)
    x = wp.clamp(mean[f,d] + sigma[f,d] * wp.randn(rng), 0.0, 1.0)
    if first == 1 and c < families.shape[0]:
        x = 0.5
    weights[c,d] = x


@wp.kernel(enable_backward=False)
def _ranks(score: wp.array(dtype=float), ranks: wp.array(dtype=int), family_ranks: wp.array(dtype=int),
           nfamilies: int):
    i = wp.tid()
    rank = int(0)
    fr = int(0)
    for j in range(score.shape[0]):
        if score[j] > score[i] or (score[j] == score[i] and j < i):
            rank += 1
            if i % nfamilies == j % nfamilies:
                fr += 1
    ranks[i] = rank
    family_ranks[i] = fr


@wp.kernel(enable_backward=False)
def _update(weights: wp.array2d(dtype=float), fr: wp.array(dtype=int),
            mean: wp.array2d(dtype=float), sigma: wp.array2d(dtype=float), elite: int):
    f, d = wp.tid()
    nf = mean.shape[0]
    total = float(0.0)
    total2 = float(0.0)
    for i in range(f, weights.shape[0], nf):
        if fr[i] < elite:
            v = weights[i,d]
            total += v
            total2 += v*v
    mu = total / float(elite)
    sd = wp.sqrt(wp.max(0.0, total2 / float(elite) - mu*mu))
    mean[f,d] = 0.25 * mean[f,d] + 0.75 * mu
    sigma[f,d] = wp.max(0.08, 0.25 * sigma[f,d] + 0.75 * sd)


@wp.kernel(enable_backward=False)
def _shortlist(ids: wp.array(dtype=int), weights: wp.array2d(dtype=float), ranks: wp.array(dtype=int),
               take: int, offset: int, switch_first: int,
               new_ids: wp.array(dtype=int), new_weights: wp.array2d(dtype=float)):
    i, d = wp.tid()
    slot = ranks[i]
    if switch_first >= 0:
        best_switch_rank = int(ids.shape[0])
        for j in range(ids.shape[0]):
            if ids[j] >= switch_first:
                best_switch_rank = wp.min(best_switch_rank,ranks[j])
        if best_switch_rank >= take and best_switch_rank < ids.shape[0]:
            if slot == take-1:
                slot = take
            elif slot == best_switch_rank:
                slot = take-1
    if slot < take:
        dst = offset + slot
        if d == 0:
            new_ids[dst] = ids[i]
        new_weights[dst,d] = weights[i,d]


@wp.kernel(enable_backward=False)
def _schedule(ids: wp.array(dtype=int), weights: wp.array2d(dtype=float),
              opponents: wp.array(dtype=int), nl: int, offset: int, seed0: int,
              pair_ids: wp.array2d(dtype=int), pair_weights: wp.array3d(dtype=float),
              seeds: wp.array(dtype=int), gold_seeds: wp.array(dtype=int)):
    w, d = wp.tid()
    job = offset+w
    side = job % 2
    layout = (job//2) % nl
    opp = (job//(2*nl)) % opponents.shape[0]
    candidate = job//(2*nl*opponents.shape[0])
    if d == 0:
        seeds[w] = seed0+layout
        gold_seeds[w] = seed0+layout+800000
        pair_ids[w,side] = ids[candidate]
        pair_ids[w,1-side] = opponents[opp]
    pair_weights[w,side,d] = weights[candidate,d]
    pair_weights[w,1-side,d] = 0.5


@wp.kernel(enable_backward=False)
def _record(offset: int, reg_score: wp.array2d(dtype=int), reg_win: wp.array(dtype=int),
            reg_valid: wp.array(dtype=int), reg_health: wp.array(dtype=int), reg_stats: wp.array2d(dtype=int),
            reg_ticks: wp.array(dtype=int), gold_win: wp.array(dtype=int), gold_valid: wp.array(dtype=int),
            gold_health: wp.array(dtype=int), gold_stats: wp.array2d(dtype=int), gold_ticks: wp.array(dtype=int),
            switches: wp.array2d(dtype=int), commits: wp.array2d(dtype=int), counts: wp.array3d(dtype=int),
            expert_switches: wp.array2d(dtype=int), records: wp.array2d(dtype=int)):
    w = wp.tid()
    side = (w+offset) % 2
    gold = reg_win[w] == -1
    valid = reg_valid[w] != 0 and (not gold or gold_valid[w] != 0)
    winner = reg_win[w]
    if gold:
        winner = gold_win[w]
    records[w,0] = int(valid)
    records[w,1] = winner
    records[w,2] = reg_score[w,0]
    records[w,3] = reg_score[w,1]
    records[w,4] = int(gold)
    records[w,5] = wp.where(gold,gold_win[w],-2)
    records[w,6] = reg_health[w]
    records[w,7] = wp.where(gold,gold_health[w],0)
    records[w,8] = reg_stats[w,0]
    records[w,9] = wp.where(gold,gold_stats[w,0],0)
    records[w,10] = reg_ticks[w]
    records[w,11] = wp.where(gold,gold_ticks[w],0)
    records[w,12] = switches[w,side]
    records[w,13] = switches[w,1-side]
    records[w,14] = commits[w,side]
    records[w,15] = commits[w,1-side]
    for k in range(12):
        records[w,16+k] = counts[w,side,k]
        records[w,28+k] = counts[w,1-side,k]
    records[w,40] = expert_switches[w,side]
    records[w,41] = expert_switches[w,1-side]


@wp.func
def _points(winner: int, side: int):
    return wp.where(winner == -1, 0.5, float(winner == side))


@wp.kernel(enable_backward=False)
def _summarize(rows: wp.array2d(dtype=int), nl: int, no: int, output: wp.array3d(dtype=float)):
    c, o = wp.tid()
    base = (c*no+o)*nl*2
    for l in range(nl):
        pair = rows[base+2*l,0] * rows[base+2*l+1,0]
        for s in range(2):
            i = base+2*l+s
            good = rows[i,0]
            winner = rows[i,1]
            p = _points(winner,s)
            output[c,o,0] += 1.0
            output[c,o,1] += float(good)
            output[c,o,2] += float(good*int(winner == s))
            output[c,o,3] += float(good*int(winner == 1-s))
            output[c,o,4] += float(good*int(winner < 0))
            output[c,o,5] += float(1-good)
            output[c,o,6] += float(good)*p
            output[c,o,7] += float(pair)
            output[c,o,8] += float(pair)*p
            output[c,o,9] += float(good*rows[i,4])


@wp.kernel(enable_backward=False)
def _objective(stats: wp.array3d(dtype=float), score: wp.array(dtype=float)):
    c = wp.tid()
    avg = float(0.0)
    worst = float(1.0)
    valid = float(0.0)
    for o in range(stats.shape[1]):
        # Lower bound on points per scheduled mirrored game; both sides must be valid.
        p = stats[c,o,8] / stats[c,o,0]
        valid += stats[c,o,7]
        avg += p
        worst = wp.min(worst,p)
    v = 0.75*avg/float(stats.shape[1]) + 0.25*worst
    score[c] = wp.where(valid > 0.0,v,-1.0)


@wp.kernel(enable_backward=False)
def _aggregate(rows: wp.array2d(dtype=int), stats: wp.array3d(dtype=float),
               totals: wp.array2d(dtype=float), actions: wp.array2d(dtype=int),
               nl: int, no: int):
    c = wp.tid()
    for o in range(no):
        for k in range(10):
            totals[c,k] += stats[c,o,k]
    valid = totals[c,1]
    pair = totals[c,7]
    totals[c,10] = wp.where(valid>0.0,totals[c,6]/wp.max(1.0,valid),-1.0)
    totals[c,11] = wp.where(pair>0.0,totals[c,8]/wp.max(1.0,pair),-1.0)
    for j in range(2*nl*no):
        i = 2*c*nl*no+j
        for k in range(30):
            actions[c,k] += rows[i,12+k]


@wp.kernel(enable_backward=False)
def _freeze(sel_ids: wp.array(dtype=int), sel_weights: wp.array2d(dtype=float),
            rank: wp.array(dtype=int), scores: wp.array(dtype=float), fixed_count: int,
            output_ids: wp.array(dtype=int), output_weights: wp.array2d(dtype=float),
            chosen: wp.array(dtype=int), deploy: wp.array(dtype=int)):
    d = wp.tid()
    best_dyn = fixed_count
    best_fixed = int(0)
    for i in range(sel_ids.shape[0]):
        if i < fixed_count and rank[i] < rank[best_fixed]:
            best_fixed = i
        if i >= fixed_count and rank[i] < rank[best_dyn]:
            best_dyn = i
    for j in range(3):
        idx = best_dyn
        if j == 1:
            idx = best_fixed
        if j == 2:
            idx = fixed_count
        if d == 0:
            output_ids[j] = sel_ids[idx]
            chosen[j] = idx
        output_weights[j,d] = sel_weights[idx,d]
    if d == 0:
        deploy[0] = wp.where(rank[best_dyn] < rank[best_fixed],0,1)
        if wp.max(scores[best_dyn],scores[best_fixed]) < 0.0:
            deploy[0] = -1


@wp.kernel(enable_backward=False)
def _choose_switch(ids: wp.array(dtype=int), ranks: wp.array(dtype=int),
                   first: int, selected: wp.array(dtype=int)):
    idx = int(-1)
    best = int(ids.shape[0])
    for i in range(ids.shape[0]):
        if ids[i] >= first and ranks[i] < best:
            best = ranks[i]
            idx = i
    selected[0] = idx


@wp.kernel(enable_backward=False)
def _pair_layout(rows: wp.array2d(dtype=int), nl: int, no: int, first: int, last: int,
                 a: int, b: int, delta: wp.array(dtype=float), count: wp.array(dtype=int)):
    layout = wp.tid()
    total = float(0.0)
    n = int(0)
    for o in range(first,last):
        ia = ((a*no+o)*nl+layout)*2
        ib = ((b*no+o)*nl+layout)*2
        if rows[ia,0]*rows[ia+1,0]*rows[ib,0]*rows[ib+1,0] != 0:
            for s in range(2):
                total += _points(rows[ia+s,1],s) - _points(rows[ib+s,1],s)
            n += 2
    delta[layout] = total
    count[layout] = n


@wp.kernel(enable_backward=False)
def _bootstrap(delta: wp.array(dtype=float), count: wp.array(dtype=int), seed: int,
               estimates: wp.array(dtype=float), values: wp.array(dtype=int)):
    i = wp.tid()
    rng = wp.rand_init(seed,i)
    total = float(0.0)
    n = int(0)
    for _ in range(count.shape[0]):
        j = wp.randi(rng,0,count.shape[0])
        total += delta[j]
        n += count[j]
    estimates[i] = wp.where(n>0,total/float(wp.max(n,1)),2.0)
    values[i] = i


@wp.kernel(enable_backward=False)
def _interval(delta: wp.array(dtype=float), count: wp.array(dtype=int),
              estimates: wp.array(dtype=float), draws: int, ret: wp.array(dtype=float)):
    s = float(0.0)
    n = int(0)
    for j in range(count.shape[0]):
        s += delta[j]
        n += count[j]
    good = int(0)
    for j in range(draws):
        if estimates[j] <= 1.0:
            good += 1
    ret[0] = float(n)
    ret[1] = wp.where(n>0,s/float(wp.max(1,n)),2.0)
    ret[2] = estimates[int(float(wp.max(0,good-1))*0.025)]
    ret[3] = estimates[int(float(wp.max(0,good-1))*0.975)]
    ret[4] = float(good)


def arr(x, dtype=int):
    return wp.array(x, dtype=dtype, device=DEVICE)


def empty(shape, dtype=float):
    return wp.empty(shape, dtype=dtype, device=DEVICE)


def full(shape, value, dtype=float):
    return wp.full(shape, value=value, dtype=dtype, device=DEVICE)


def launch(fn, dim, inputs):
    wp.launch(fn, dim=dim, inputs=inputs, device=DEVICE)


def stats_for(rows, nc, no, nl, nf=1):
    stats = wp.zeros((nc,no,len(STAT_COLS)), dtype=float, device=DEVICE)
    score = empty(nc)
    rank, fr = empty(nc,int), empty(nc,int)
    launch(_summarize,(nc,no),[rows,nl,no,stats])
    launch(_objective,nc,[stats,score])
    launch(_ranks,nc,[score,rank,fr,nf])
    return stats, score, rank, fr


def interval(rows, nl, no, first, last, a, b):
    delta, count = empty(nl), empty(nl,int)
    keys, values = empty(2*BOOT), empty(2*BOOT,int)
    result = empty(5)
    launch(_pair_layout,nl,[rows,nl,no,first,last,a,b,delta,count])
    launch(_bootstrap,BOOT,[delta,count,57291,keys,values])
    wp.utils.radix_sort_pairs(keys,values,BOOT)
    launch(_interval,1,[delta,count,keys,BOOT,result])
    n, effect, low, high, draws = result.numpy().tolist()
    return dict(common_valid_games=int(n), points_rate_difference=effect if n else None,
                layout_bootstrap_95=[low,high] if draws else None, nonempty_draws=int(draws))


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def digests():
    files = ("device_search.py","device_policy.py","device_arena.py","warp_match.py","device_mixtures.py")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in files}


def terminal(seeds, pair_ids, weights, golden, ticks):
    from win_lab.device_arena import DeviceArena
    from win_lab.device_policy import DevicePolicy

    arena = DeviceArena(seeds,golden=golden)
    policy = DevicePolicy(seeds.shape[0],pair_ids,weights,device=DEVICE)
    for _ in range(ticks):
        cars, pieces = arena.observe()
        policy.control(cars,pieces,arena.ticks,arena.cmd,golden=golden,active=arena.active)
        arena.step()
    result = arena.finish()
    return (result, arena.ticks, policy.switches, policy.commits, policy.action_counts, policy.expert_switches)


def smoke_match():
    from win_lab.device_arena import DeviceArena
    from win_lab.device_policy import DevicePolicy, POLICY_ID
    ids = arr([[POLICY_ID["adaptive_balanced"],POLICY_ID["direct"]],
               [POLICY_ID["direct"],POLICY_ID["adaptive_balanced"]]])
    weights = full((2,2,K),0.5)
    observed = {}
    for golden in (False,True):
        seeds = arr([26100+800000*int(golden)]*2)
        arena = DeviceArena(seeds,golden=golden)
        policy = DevicePolicy(2,ids,weights,device=DEVICE)
        for _ in range(8):
            cars, pieces = arena.observe()
            policy.control(cars,pieces,arena.ticks,arena.cmd,golden=golden,active=arena.active)
            arena.step()
        observed["golden" if golden else "regulation"] = dict(
            physics_ticks=arena.ticks.numpy().tolist(),commits=policy.commits.numpy().tolist(),
            action_counts=policy.action_counts.numpy().tolist(),health=arena.health.numpy().tolist())
    print(json.dumps({"partial_control_ticks_each_period":8,"two_worlds":observed}))


def batch(ids, weights, opponents, nl, offset, width, seed0, reg_ticks, gold_ticks):
    pair_ids = empty((width,2),int)
    pair_weights = empty((width,2,K))
    seeds, gold_seeds = empty(width,int), empty(width,int)
    launch(_schedule,(width,K),[ids,weights,opponents,nl,offset,seed0,pair_ids,pair_weights,seeds,gold_seeds])
    r, rt, switch, commit, counts, experts = terminal(seeds,pair_ids,pair_weights,False,reg_ticks)
    g, gt, _, _, _, _ = terminal(gold_seeds,pair_ids,pair_weights,True,gold_ticks)
    raw = empty((width,NCOLS),int)
    launch(_record,width,[offset,r["score"],r["winner"],r["valid"],r["health"],r["stats"],rt,
                          g["winner"],g["valid"],g["health"],g["stats"],gt,switch,commit,counts,experts,raw])
    return raw


def run_stage(args, stage, ids, weights, opp_ids, layouts, seed0, nf=1):
    total = ids.shape[0]*len(opp_ids)*layouts*2
    folder = args.out/stage
    folder.mkdir(parents=True,exist_ok=True)
    rows = empty((total,NCOLS),int)
    opponents = arr(opp_ids)
    started = time.monotonic()
    for offset in range(0,total,args.batch):
        width = min(args.batch,total-offset)
        path = folder/f"jobs_{offset:06}_{width}.npy"
        if path.exists():
            data = np.load(path,allow_pickle=False)
            if data.shape != (width,NCOLS) or data.dtype != np.int32:
                raise ValueError(f"Incompatible checkpoint {path}")
            raw = arr(data)
        else:
            raw = batch(ids,weights,opponents,layouts,offset,width,seed0,800,400)
            # Only completed terminal outcomes leave the device, for checkpoint IO.
            with path.with_suffix(".tmp").open("wb") as file:
                np.save(file,raw.numpy(),allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
            print(f"{stage} {offset+width}/{total}, {time.monotonic()-started:.1f}s",flush=True)
        wp.copy(rows.flatten(),raw.flatten(),dest_offset=offset*NCOLS,count=width*NCOLS)
    stats, score, rank, fr = stats_for(rows,ids.shape[0],len(opp_ids),layouts,nf)
    totals = wp.zeros((ids.shape[0],12), dtype=float, device=DEVICE)
    actions = wp.zeros((ids.shape[0],30), dtype=int, device=DEVICE)
    launch(_aggregate,ids.shape[0],[rows,stats,totals,actions,layouts,len(opp_ids)])
    atomic_json(folder/"summary.json",dict(first_seed=seed0,layouts=layouts,opponent_ids=opp_ids,
                candidate_ids=ids.numpy().tolist(),normalized_weights=weights.numpy().tolist(),
                statistics=stats.numpy().tolist(),selection_objective=score.numpy().tolist(),
                totals=totals.numpy().tolist(),regulation_action_totals=actions.numpy().tolist(),
                ranks=rank.numpy().tolist(),stage_wall_seconds=round(time.monotonic()-started,3)))
    return rows, score, rank, fr


def kernel_check():
    # Four mirrored games for each controller, one invalid case and one unresolved case.
    fake = np.zeros((8,NCOLS),dtype=np.int32)
    fake[:,0] = (1,1,1,1,1,1,0,1)
    fake[:,1] = (0,1,0,-1,1,0,1,0)
    rows = arr(fake)
    stats, score, rank, fr = stats_for(rows,2,2,1)
    assert stats.numpy()[0].tolist() == [[2,2,2,0,0,0,2,2,2,0],
                                          [2,2,1,0,1,0,1.5,2,1.5,0]]
    assert stats.numpy()[1,1].tolist() == [2,1,0,1,0,1,0,0,0,0]
    assert score.numpy().tolist() == [0.84375,0.0] and rank.numpy().tolist()==[0,1]
    assert interval(rows,1,2,0,2,0,1)["layout_bootstrap_95"]==[1.0,1.0]
    totals = wp.zeros((2,12),dtype=float,device=DEVICE)
    actions = wp.zeros((2,30),dtype=int,device=DEVICE)
    launch(_aggregate,2,[rows,stats,totals,actions,1,2])
    assert totals.numpy()[0].tolist()==[4,4,3,0,1,0,3.5,4,3.5,0,0.875,0.875]
    ids, w = empty(8,int), empty((8,K))
    mu, sd = full((2,K),0.5), full((2,K),0.3)
    launch(_population,(8,K),[ids,w,arr([8,9]),mu,sd,100,1])
    scores = arr([0.0,0.3,0.4,0.5,0.9,0.7,1.0,0.1],float)
    ranks, frs = empty(8,int), empty(8,int)
    launch(_ranks,8,[scores,ranks,frs,2])
    launch(_update,(2,K),[w,frs,mu,sd,2])
    assert frs.numpy().tolist()==[3,2,2,1,1,0,0,3]
    assert (mu.numpy()!=0.5).any()
    out_i, out_w = empty(3,int), empty((3,K))
    chosen, deploy = empty(3,int), empty(1,int)
    launch(_freeze,K,[ids,w,ranks,scores,2,out_i,out_w,chosen,deploy])
    assert chosen.numpy().tolist()==[6,1,2] and deploy.numpy().tolist()==[0]
    selected = empty(2,int)
    sw = empty(1,int)
    mix_ids = arr([8,20,9,21])
    mix_rank = arr([0,3,1,2])
    launch(_shortlist,(4,K),[mix_ids,full((4,K),0.5),mix_rank,2,0,20,selected,empty((2,K))])
    assert selected.numpy().tolist()==[8,21]
    launch(_choose_switch,1,[mix_ids,mix_rank,20,sw])
    assert sw.numpy().tolist()==[3]
    print("CUDA optimizer, paired outcomes, pending mass, invalid jobs, freeze, and bootstrap passed.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("smoke",*PRESETS), default="quick")
    parser.add_argument("--kernel-check",action="store_true")
    parser.add_argument("--batch","--batch-size",type=int,default=32)
    parser.add_argument("--out",type=Path,default=Path("win_lab/results/device_search"))
    parser.add_argument("--stop-after-selection",action="store_true")
    args = parser.parse_args()
    if args.batch<1:
        parser.error("batch must be positive")
    wp.init()
    if not wp.is_cuda_available() or not wp.get_device(DEVICE).is_cuda:
        raise RuntimeError("CUDA is required")
    if args.kernel_check:
        return kernel_check()
    from win_lab.device_policy import ACTIONS, FEATURES, POLICY_ID, POLICY_NAMES
    if len(FEATURES)!=K or len(ACTIONS)!=12:
        raise RuntimeError("Device controller schema changed")
    if args.preset=="smoke":
        return smoke_match()
    design = PRESETS[args.preset]
    families = FULL_FAMILIES if args.preset=="full" else FAMILIES
    family_ids = arr([POLICY_ID[n] for n in families])
    known_ids = [POLICY_ID[n] for n in KNOWN]
    fixed_ids = [POLICY_ID[n] for n in FIXED]
    nfixed = len(FIXED)
    nshort = design.generations*design.shortlist_per_generation
    nselect = nfixed+1+nshort
    args.out.mkdir(parents=True,exist_ok=True)
    model = dict(version=1,preset=args.preset,design=asdict(design),batch=args.batch,
                 gpu=wp.get_device(DEVICE).name,warp=wp.__version__,source_sha256=digests(),
                 seeds=SEEDS,cem_seed_base=47311,controller_names=list(POLICY_NAMES),families=families,
                 features=list(FEATURES),actions=list(ACTIONS),training_opponents=KNOWN,
                 opponents_new_in_blind=HELD,fixed_selection_candidates=FIXED,
                 selection_objective="0.75 mean + 0.25 worst opponent, per scheduled game: only complete valid side-swaps contribute points; valid pending mass awards 0.5",
                 shortlist="Top candidates per generation. Full reserves one of those slots for the highest-ranked explicit expert switcher if none were already admitted.",
                 outcome_statistics=STAT_COLS,terminal_columns=BASE_COLS+tuple("candidate_"+n for n in ACTIONS)+tuple("opponent_"+n for n in ACTIONS)+EXPERT_COLS,
                 totals_columns=STAT_COLS+("points_per_valid","points_per_valid_mirrored_game"),
                 action_totals_columns=BASE_COLS[12:]+tuple("candidate_"+n for n in ACTIONS)+tuple("opponent_"+n for n in ACTIONS)+EXPERT_COLS,
                 row_order="C-contiguous [candidate, opponent, layout, candidate_color]; red=0, white=1; score from as-played color; winner=-1 pending, gold_winner=-2 unused",
                 policy_history="commit and switch counts for regulation only; archived even if a terminal diagnostic failed",
                 pairing="Identical device layout seed and observation noise, candidate colors swapped. Gold layout seed=regulation+800000",
                 cem_reference="https://github.com/facebookresearch/mbrl-lib/blob/main/mbrl/planning/trajectory_opt.py")
    manifest = args.out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf8"))!=json.loads(json.dumps(model)):
        raise RuntimeError("Output directory belongs to a different configuration or source revision")
    atomic_json(manifest,model)
    nf = len(families)
    mu, sd = full((nf,K),0.5), full((nf,K),0.30)
    sel_ids = arr(fixed_ids+[POLICY_ID[FAMILIES[0]]]+[0]*nshort)
    sel_weights = full((nselect,K),0.5)
    for gen in range(design.generations):
        ids, weights = empty(design.pop,int), empty((design.pop,K))
        launch(_population,(design.pop,K),[ids,weights,family_ids,mu,sd,47311+gen,int(gen==0)])
        _, score, rank, fr = run_stage(args,f"train_{gen:02}",ids,weights,known_ids,
                                      design.train_layouts,SEEDS["train"],nf)
        elite = max(2,math.ceil((design.pop//nf)*0.25))
        launch(_update,(nf,K),[weights,fr,mu,sd,elite])
        launch(_shortlist,(design.pop,K),[ids,weights,rank,design.shortlist_per_generation,
                nfixed+1+gen*design.shortlist_per_generation,
                POLICY_ID["switch_raid_return"] if args.preset=="full" else -1,sel_ids,sel_weights])
    _, score, rank, _ = run_stage(args,"selection",sel_ids,sel_weights,known_ids,
                                  design.selection_layouts,SEEDS["selection"])
    finalists, fw = empty(3,int), empty((3,K))
    chosen, deployment = empty(3,int),empty(1,int)
    launch(_freeze,K,[sel_ids,sel_weights,rank,score,nfixed,finalists,fw,chosen,deployment])
    deploy = int(deployment.numpy()[0])
    if deploy < 0:
        raise RuntimeError("Selection produced no valid mirrored results; no deployment was frozen")
    ids_host, weights_host = finalists.numpy().tolist(), fw.numpy().tolist()
    labels = ["best_adaptive","best_fixed","neutral_adaptive"]
    deployment_json = dict(policy_name=POLICY_NAMES[ids_host[deploy]],weights=weights_host[deploy],
         features=list(FEATURES),selection=labels[deploy],source_sha256=model["source_sha256"],
         all_finalists=[dict(label=labels[j],policy_name=POLICY_NAMES[ids_host[j]],weights=weights_host[j])
                        for j in range(3)],selection_rows=chosen.numpy().tolist(),selected_before_blind=True)
    atomic_json(args.out/"deployment.json",deployment_json)
    selected_rows=chosen.numpy().tolist()
    atomic_json(args.out/"best_adaptive.json",dict(policy_name=POLICY_NAMES[ids_host[0]],weights=weights_host[0],
        features=list(FEATURES),selection_row=selected_rows[0],source_sha256=model["source_sha256"],
        selected_before_blind=True,selected_as_overall=deploy==0))
    if args.preset=="full":
        pick=empty(1,int)
        launch(_choose_switch,1,[sel_ids,rank,POLICY_ID["switch_raid_return"],pick])
        j = int(pick.numpy()[0])
        if j<0:
            raise RuntimeError("Full selection is missing an expert-switching controller")
        atomic_json(args.out/"best_switch.json",dict(policy_name=POLICY_NAMES[int(sel_ids.numpy()[j])],
            weights=sel_weights.numpy()[j].tolist(),features=list(FEATURES),selection_row=j,
            source_sha256=model["source_sha256"],selected_before_blind=True,
            selected_as_overall=j==selected_rows[deploy],
            evaluated_in_blind=j in selected_rows))
    if args.stop_after_selection:
        return
    blind_opponents = [POLICY_ID[n] for n in KNOWN+HELD]
    rows, _, _, _ = run_stage(args,"blind",finalists,fw,blind_opponents,design.blind_layouts,SEEDS["blind"])
    comparisons = {}
    for left,right in ((0,1),(0,2),(1,2)):
        comparisons[f"{labels[left]}_minus_{labels[right]}"] = {
            name: interval(rows,design.blind_layouts,len(blind_opponents),first,last,left,right)
            for name,first,last in (("all",0,8),("seen_opponents",0,4),("new_opponents",4,8))}
    atomic_json(args.out/"blind_comparisons.json",dict(preselected=labels[deploy],paired=comparisons,
        interval_method="Resample entire fixed layout clusters with replacement 2048 times on CUDA, retaining both colors and opponents; compare only jointly valid mirrored pairs. Endpoints are empirical percentiles."))
    print(f"Completed {args.preset}, frozen deployment {deployment_json['policy_name']}",flush=True)


if __name__ == "__main__":
    main()
