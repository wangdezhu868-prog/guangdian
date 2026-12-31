"""预注册实验：比赛中继续换专家，有没有增加已判定的胜场？

从仓库根目录使用 GPU 环境运行 `python -m win_lab.device_switch_trial
--run win_lab/results/device_campaign --batch-layouts 2`。结果在选型目录的 switch_trial/。

固定使用赛前选型产生的 best_switch.json、布局 74600–74611、direct/poach/sweep/guard
四个对手，每种双方换色。每局同时比较原组合、常规赛锁定首位有效专家两种干预。
首次有效决策是最近一帧相机实际检测到至少两枚棋，并发生一次新的路线提交。
同一拍先由原组合规划并执行，再锁其专家编号。金球重摆，两组均使用原组合的首球规则。
主指标是动态组减锁定组的已判定胜场率；待称重独列，计入有效场数。另报待称重折半的
差值；两项区间均整布局配对重采样。比较所有预定场次，未触发锁定的场次照常纳入。
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from win_lab.device_arena import DeviceArena, _new_frame
from win_lab.device_mixtures import MIX_NAMES
from win_lab.device_policy import ACTIONS, POLICY_ID, POLICY_NAMES, DevicePolicy
from win_lab.device_search import (BOOT, DEVICE, K, arr, atomic_json, digests, empty,
                                   full, interval, launch, terminal)
from win_lab.live_device import DEFAULT_MODEL, read_model


FIRST, LAYOUTS = 74600, 12
OPPONENTS = ("direct", "poach", "sweep", "guard")
BRANCHES = ("dynamic", "freeze_first_expert")
# The first five entries are compatible with device_search.interval().
COLUMNS = ("valid", "winner", "reg_red", "reg_white", "did_gold", "gold_winner",
           "reg_health", "gold_health", "reg_resets", "gold_resets", "commits",
           "action_switches", "expert_switches", "first_frame_with_two_tick", "trigger_tick",
           "trigger_expert", "trigger_action", "trigger_count", "trigger_pose_x_tenth_mm",
           "trigger_pose_y_tenth_mm", "post_trigger_expert_switches", "post_trigger_commits",
           "final_expert", "seed", "opponent_index", "candidate_color", "branch")
SUMMARY = ("scheduled", "valid", "wins", "losses", "pending_mass", "invalid", "overtimes",
           "eligible", "changed_expert_after_trigger", "expert_switches_after_trigger",
           "action_switches", "commits_after_trigger", "frozen_expert_violations", "expert_switches")
AUDIT = ("paired_games", "neither_triggered", "at_least_one_triggered", "both_triggered",
         "both_same_trigger_tick", "both_same_initial_expert", "both_same_initial_action",
         "both_same_fresh_count", "both_same_tick_expert_action_count", "max_pose_delta_tenth_mm_axis",
         "common_valid_games", "wins_gained_by_dynamic", "wins_lost_by_dynamic")


@wp.kernel(enable_backward=False)
def _schedule(start: int, gold: int, selected: int, opponents: wp.array(dtype=int),
              selected_weights: wp.array(dtype=float), seeds: wp.array(dtype=int),
              ids: wp.array2d(dtype=int), weights: wp.array3d(dtype=float)):
    w, k = wp.tid()
    side = w % 2
    # Regulation order [layout, opponent, branch, candidate color]. Golden order
    # [layout, opponent, candidate color]: both interventions share this reset.
    block = wp.where(gold == 1, w // 2, w // 4)
    opponent = block % 4
    layout = start + block // 4
    if k == 0:
        seeds[w] = 74600 + layout + 800000 * gold
        ids[w, side] = selected
        ids[w, 1-side] = opponents[opponent]
    weights[w, side, k] = selected_weights[k]
    weights[w, 1-side, k] = 0.5


@wp.kernel(enable_backward=False)
def _lock(cars: wp.array3d(dtype=float), pieces: wp.array4d(dtype=float),
          ticks: wp.array(dtype=int), active: wp.array(dtype=int), due: wp.array2d(dtype=int),
          commits: wp.array2d(dtype=int), experts: wp.array2d(dtype=int),
          changes: wp.array2d(dtype=int), actions: wp.array2d(dtype=int),
          ids: wp.array2d(dtype=int), state: wp.array2d(dtype=int)):
    w = wp.tid()
    if active[w] == 0 or state[w, 3] >= 0:
        return
    side = w % 2
    tick = ticks[w]
    if _new_frame(tick):
        fresh = int(0)
        for j in range(32):
            if pieces[w, side, j, 4] == 0.0:
                fresh += 1
        state[w, 1] = fresh
        if fresh >= 2 and state[w, 2] < 0:
            state[w, 2] = tick
    previous = state[w, 0]
    current = commits[w, side]
    state[w, 0] = current
    expert = experts[w, side]
    if state[w, 1] >= 2 and due[w, side] != 0 and current > previous and expert >= 0:
        state[w, 3] = tick
        state[w, 4] = expert
        state[w, 5] = actions[w, side]
        state[w, 6] = changes[w, side]
        state[w, 7] = current
        state[w, 8] = int(wp.round(10.0*cars[w, side, 0]))
        state[w, 9] = int(wp.round(10.0*cars[w, side, 1]))
        if (w // 2) % 2 == 1:
            ids[w, side] = expert


@wp.kernel(enable_backward=False)
def _collect(start: int, reg_score: wp.array2d(dtype=int), reg_win: wp.array(dtype=int),
             reg_valid: wp.array(dtype=int), reg_health: wp.array(dtype=int), reg_stats: wp.array2d(dtype=int),
             golden_win: wp.array(dtype=int), golden_valid: wp.array(dtype=int),
             golden_health: wp.array(dtype=int), golden_stats: wp.array2d(dtype=int),
             commits: wp.array2d(dtype=int), switches: wp.array2d(dtype=int), expert: wp.array2d(dtype=int),
             changes: wp.array2d(dtype=int), state: wp.array2d(dtype=int), rows: wp.array2d(dtype=int)):
    w = wp.tid()
    side = w % 2
    g = (w//4)*2+side
    overtime = reg_win[w] < 0
    valid = reg_valid[w] != 0 and (not overtime or golden_valid[g] != 0)
    rows[w, 0] = int(valid)
    rows[w, 1] = wp.where(overtime, golden_win[g], reg_win[w])
    rows[w, 2] = reg_score[w, 0]
    rows[w, 3] = reg_score[w, 1]
    rows[w, 4] = int(overtime)
    rows[w, 5] = wp.where(overtime, golden_win[g], -2)
    rows[w, 6] = reg_health[w]
    rows[w, 7] = wp.where(overtime, golden_health[g], 0)
    rows[w, 8] = reg_stats[w, 0]
    rows[w, 9] = wp.where(overtime, golden_stats[g, 0], 0)
    rows[w, 10] = commits[w, side]
    rows[w, 11] = switches[w, side]
    rows[w, 12] = changes[w, side]
    rows[w, 13] = state[w, 2]
    rows[w, 14] = state[w, 3]
    rows[w, 15] = state[w, 4]
    rows[w, 16] = state[w, 5]
    rows[w, 17] = state[w, 1]
    rows[w, 18] = state[w, 8]
    rows[w, 19] = state[w, 9]
    triggered = state[w, 3] >= 0
    rows[w, 20] = wp.where(triggered, changes[w, side]-state[w, 6], 0)
    rows[w, 21] = wp.where(triggered, commits[w, side]-state[w, 7], 0)
    rows[w, 22] = expert[w, side]
    rows[w, 23] = 74600 + start + w//16
    rows[w, 24] = (w//4) % 4
    rows[w, 25] = side
    rows[w, 26] = (w//2) % 2


@wp.kernel(enable_backward=False)
def _order(local: wp.array2d(dtype=int), rows: wp.array2d(dtype=int), decided: wp.array2d(dtype=int)):
    w, k = wp.tid()
    side = local[w, 25]
    layout = local[w, 23] - 74600
    dest = ((local[w, 26]*4+local[w, 24])*12+layout)*2+side
    rows[dest, k] = local[w, k]
    if k == 0:
        decided[dest, 0] = local[w, 0]
    if k == 1:
        # Projection for the win-indicator CI only. The public match row retains
        # winner=-1 for unresolved mass. A pending game has zero confirmed wins.
        decided[dest, 1] = wp.where(local[w, 1] == -1, 1-side, local[w, 1])


@wp.kernel(enable_backward=False)
def _totals(rows: wp.array2d(dtype=int), totals: wp.array3d(dtype=int), audit: wp.array2d(dtype=int)):
    branch, group = wp.tid()
    no = int(4)
    for o in range(no):
        if group < no and group != o:
            continue
        for l in range(12):
            for s in range(2):
                i = ((branch*no+o)*12+l)*2+s
                valid = rows[i, 0]
                won = rows[i, 1]
                lock = rows[i, 14] >= 0
                totals[branch, group, 0] += 1
                totals[branch, group, 1] += valid
                totals[branch, group, 2] += valid*int(won == s)
                totals[branch, group, 3] += valid*int(won == 1-s)
                totals[branch, group, 4] += valid*int(won == -1)
                totals[branch, group, 5] += 1-valid
                totals[branch, group, 6] += valid*rows[i, 4]
                # Intervention/adherence diagnostics cover every scheduled game.
                totals[branch, group, 7] += int(lock)
                totals[branch, group, 8] += int(rows[i, 20] > 0)
                totals[branch, group, 9] += rows[i, 20]
                totals[branch, group, 10] += rows[i, 11]
                totals[branch, group, 11] += rows[i, 21]
                totals[branch, group, 12] += int(branch == 1 and lock and (rows[i, 20] > 0 or rows[i, 15] != rows[i, 22]))
                totals[branch, group, 13] += rows[i, 12]
                if branch == 0:
                    j = i + 96
                    first = lock
                    second = rows[j, 14] >= 0
                    audit[group, 0] += 1
                    audit[group, 1] += int(not first and not second)
                    audit[group, 2] += int(first or second)
                    if first and second:
                        tick = rows[i, 14] == rows[j, 14]
                        expert = rows[i, 15] == rows[j, 15]
                        move = rows[i, 16] == rows[j, 16]
                        count = rows[i, 17] == rows[j, 17]
                        audit[group, 3] += 1
                        audit[group, 4] += int(tick)
                        audit[group, 5] += int(expert)
                        audit[group, 6] += int(move)
                        audit[group, 7] += int(count)
                        audit[group, 8] += int(tick and expert and move and count)
                        dx = wp.abs(rows[i, 18]-rows[j, 18])
                        dy = wp.abs(rows[i, 19]-rows[j, 19])
                        audit[group, 9] = wp.max(audit[group, 9], wp.max(dx, dy))
                    admitted = rows[i, 0]*rows[j, 0]*rows[i^1, 0]*rows[j^1, 0]
                    audit[group, 10] += admitted
                    audit[group, 11] += admitted*int(won == s and rows[j, 1] != s)
                    audit[group, 12] += admitted*int(won != s and rows[j, 1] == s)


def scheduled(start, layouts, golden, model_id, opponents, weights):
    width = layouts*(8 if golden else 16)
    seeds, ids, params = empty(width, int), empty((width, 2), int), empty((width, 2, K))
    launch(_schedule, (width, K), [start, int(golden), model_id, opponents, weights, seeds, ids, params])
    return seeds, ids, params


def regulation(seeds, ids, weights):
    arena = DeviceArena(seeds)
    policy = DevicePolicy(arena.n, ids, weights, device=DEVICE)
    state = full((arena.n, 10), -1, int)
    for _ in range(arena.max_control_steps):
        cars, pieces = arena.observe()
        policy.control(cars, pieces, arena.ticks, arena.cmd, active=arena.active)
        launch(_lock, arena.n, [cars, pieces, arena.ticks, arena.active, policy.due, policy.commits,
                               policy.expert_ids, policy.expert_switches, policy.actions, policy.policy_ids, state])
        arena.step()
    return arena.finish(), policy.commits, policy.switches, policy.expert_ids, policy.expert_switches, state


def run_batch(start, layouts, model_id, opponents, weights):
    r, commits, actions, experts, changes, state = regulation(*scheduled(start, layouts, False, model_id, opponents, weights))
    gold_seeds, gold_ids, gold_weights = scheduled(start, layouts, True, model_id, opponents, weights)
    g = terminal(gold_seeds, gold_ids, gold_weights, True, 400)[0]
    width = 16*layouts
    local = empty((width, len(COLUMNS)), int)
    launch(_collect, width, [start, r['score'], r['winner'], r['valid'], r['health'], r['stats'],
                            g['winner'], g['valid'], g['health'], g['stats'], commits, actions, experts, changes, state, local])
    return local


def run(args):
    run_dir = args.run
    src = digests()
    config = json.loads((run_dir/'manifest.json').read_text(encoding='utf8'))
    path = run_dir/'best_switch.json'
    saved = json.loads(path.read_text(encoding='utf8'))
    name, weights = read_model(path)
    if name not in MIX_NAMES or not saved.get('selected_before_blind') or config['preset'] != 'full':
        raise ValueError('Expected the explicit switching model from full pre-blind selection')
    if config['source_sha256'] != src or saved['source_sha256'] != src:
        raise ValueError('Selected model and frozen simulation source revisions must match')
    for stage in ('train', 'selection', 'blind'):
        start = config['seeds'][stage]
        if FIRST < start+config['design'][stage+'_layouts'] and start < FIRST+LAYOUTS:
            raise ValueError('The preregistered layouts overlap the production layouts')
    if not wp.is_cuda_available() or not wp.get_device(DEVICE).is_cuda:
        raise RuntimeError('CUDA is required')
    directory = run_dir/'switch_trial'
    directory.mkdir(exist_ok=True)
    manifest = dict(first_seed=FIRST, layouts=LAYOUTS, gold_seed_offset=800000, opponents=list(OPPONENTS),
                    branches=list(BRANCHES), game_count=192, batch_layouts=args.batch_layouts,
                    source_sha256=src, trial_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), model_name=name,
                    weights=weights, selection_row=saved['selection_row'], actions=list(ACTIONS),
                    experts=list(POLICY_NAMES), row_columns=list(COLUMNS), bootstrap_layout_draws=BOOT,
                    protocol=__doc__, row_order='[branch,opponent,layout,candidate_color]; red=0,white=1,winner=-1 pending,unused gold=-2',
                    trigger='Most recent actual camera frame has >=2 fresh tracks; first new route commit with an expert. Trigger pose is the local measured pose. Same-tick safety yield remains active.',
                    valid_pairs='Each opponent/layout contrast requires valid outcomes in both branches and both colors. Ungated descriptive W/L/pending counts use individual valid games.',
                    gold='One independent reset for each layout/opponent/color, both branches use identical original policy and selected weights; only needed golden outcomes count.')
    manifest_path = directory/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf8')) != manifest:
        raise ValueError('Output directory belongs to a different protocol, model, revision or batch grouping')
    atomic_json(manifest_path, manifest)
    opponents = arr([POLICY_ID[n] for n in OPPONENTS])
    params = arr(weights, float)
    rows, decided = empty((192, len(COLUMNS)), int), empty((192, 2), int)
    began = time.monotonic()
    for start in range(0, LAYOUTS, args.batch_layouts):
        n = min(args.batch_layouts, LAYOUTS-start)
        checkpoint = directory/f'layouts_{FIRST+start}_{n}.npy'
        if checkpoint.exists():
            host = np.load(checkpoint, allow_pickle=False)
            if host.shape != (16*n, len(COLUMNS)) or host.dtype != np.int32:
                raise ValueError(f'Incompatible checkpoint {checkpoint}')
            local = arr(host)
        else:
            local = run_batch(start, n, POLICY_ID[name], opponents, params)
            tmp = checkpoint.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.save(stream, local.numpy(), allow_pickle=False)
            tmp.replace(checkpoint)
        launch(_order, local.shape, [local, rows, decided])
        print(f'{16*(start+n)}/192 switch trials, {time.monotonic()-began:.1f}s', flush=True)
    summaries = wp.zeros((2, 5, len(SUMMARY)), dtype=int, device=DEVICE)
    audits = wp.zeros((5, len(AUDIT)), dtype=int, device=DEVICE)
    launch(_totals, (2, 5), [rows, summaries, audits])
    results = {}
    sums, pairs = summaries.numpy().tolist(), audits.numpy().tolist()
    for group, label in enumerate((*OPPONENTS, 'all')):
        lo, hi = (0, 4) if group == 4 else (group, group+1)
        confirmed = interval(decided, LAYOUTS, 4, lo, hi, 0, 1)
        confirmed['confirmed_win_rate_difference'] = confirmed.pop('points_rate_difference')
        results[label] = dict(dynamic_minus_frozen_confirmed_win_rate=confirmed,
                              dynamic_minus_frozen_half_credit_points=interval(rows, LAYOUTS, 4, lo, hi, 0, 1),
                              paired_trigger_and_outcome_audit=dict(zip(AUDIT, pairs[group])),
                              branches={b: dict(zip(SUMMARY, sums[i][group])) for i, b in enumerate(BRANCHES)})
    atomic_json(directory/'summary.json', dict(primary='all.dynamic_minus_frozen_confirmed_win_rate',
                model=name, comparisons=results, elapsed_this_invocation_seconds=time.monotonic()-began))
    atomic_json(directory/'matches.json', dict(columns=COLUMNS, rows=rows.numpy().tolist()))
    print(json.dumps(results['all'], indent=2), flush=True)
    if results['all']['branches'][BRANCHES[1]]['frozen_expert_violations']:
        raise RuntimeError('Frozen expert changed after intervention; inspect summary before interpreting')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=DEFAULT_MODEL.parent)
    parser.add_argument('--batch-layouts', type=int, default=2, help='Layouts per batch (16 regulation games per layout)')
    arguments = parser.parse_args()
    if not 1 <= arguments.batch_layouts <= LAYOUTS:
        parser.error('--batch-layouts must be between 1 and 12')
    with wp.ScopedDevice(DEVICE):
        run(arguments)
