"""Three-second minimum dwell after a committed moving expert route.

Preregistered response to alternating clear/scout near the end of a previously
observed replay. Only the 3 s candidate is evaluated. Browning et al. (2005),
STP §5.2–5.3, describe separate play applicability/termination conditions and
a preference for the current role assignment. The 3 s minimum is our hypothesis.
https://www.cs.cmu.edu/~mmv/papers/05STP-IEEE.pdf#page=19

Run in the project GPU environment: python -m win_lab.device_dwell --batch-layouts 3
For onboard use construct LiveDwellPolicy("red"), call reset(), then repeatedly
call command(packet, own_xy=(x_mm, y_mm), elapsed_s=t, opponent_xy=optional_xy).
Call reset(golden=True) after the official overtime reset.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from win_lab.device_arena import DeviceArena
from win_lab.device_mixtures import MIX_NAMES, choose_expert
from win_lab.device_policy import DevicePolicy, POLICY_ID, POLICY_NAMES
from win_lab.device_search import BOOT, DEVICE, K, arr, atomic_json, digests, empty, interval, launch, terminal
from win_lab.live_device import DEFAULT_MODEL, LivePolicy, read_model


FIRST = 6507100
LAYOUTS = 12
OPPONENTS = ("direct", "poach", "raid", "switch_gate_race")
BRANCHES = ("original", "dwell_3s")
BASE_MODEL = DEFAULT_MODEL.with_name("best_switch.json")
DWELL_TICKS = wp.constant(600)  # 5 ms per physics tick
LATE_TICK = wp.constant(21200)  # 106.0 s up to the 120.0 s regular time limit
LEDGER = ("moving_expert_plus_one", "last_new_expert_tick", "moving_commits",
          "moving_expert_changes", "minimum_change_interval_ticks", "sub_3s_changes",
          "closing_expert_changes", "otherwise_requested_changes_suppressed",
          "closing_suppressions", "first_moving_expert_plus_one", "first_moving_tick",
          "last_moving_action_plus_one", "closing_clear_scout_alternations")
COLUMNS = ("valid", "winner", "reg_red", "reg_white", "did_gold", "gold_winner", "reg_health",
           "gold_health", "reg_resets", "gold_resets", "all_expert_changes", "all_action_changes",
           "all_commits", "seed", "opponent_index", "candidate_color", "branch",
           "reference_side_ticks", "reference_mismatching_side_ticks", *LEDGER)
TOTALS = ("scheduled", "valid", "wins", "losses", "pending_mass", "invalid", "overtimes",
          "moving_commits", "moving_expert_changes", "games_with_moving_expert_change",
          "minimum_change_interval_ticks_or_minus_one", "sub_3s_changes",
          "closing_expert_changes", "otherwise_requested_changes_suppressed",
          "closing_suppressions", "closing_clear_scout_alternations", "reference_side_ticks",
          "reference_mismatching_side_ticks", "all_expert_changes", "games_with_a_moving_route")


@wp.kernel(enable_backward=False)
def _gate(base: wp.array2d(dtype=int), enabled: wp.array2d(dtype=int), ticks: wp.array(dtype=int),
          history: wp.array3d(dtype=int), golden: int, effective: wp.array2d(dtype=int)):
    w, t = wp.tid()
    style = base[w,t]
    ack = history[w,t,0]
    if golden == 0 and enabled[w,t] == 1 and ack > 0 and ticks[w]-history[w,t,1] < DWELL_TICKS:
        style = ack-1
    effective[w,t] = style


@wp.kernel(enable_backward=False)
def _acknowledge(base: wp.array2d(dtype=int), enabled: wp.array2d(dtype=int), ticks: wp.array(dtype=int),
                 cars: wp.array3d(dtype=float), context: wp.array3d(dtype=float), live: wp.array(dtype=int),
                 due: wp.array2d(dtype=int), actions: wp.array2d(dtype=int), experts: wp.array2d(dtype=int),
                 cmd: wp.array2d(dtype=float), history: wp.array3d(dtype=int)):
    w, t = wp.tid()
    if live[w] == 0 or due[w,t] == 0:
        return
    tick = ticks[w]
    old = history[w,t,0]-1
    dt = tick-history[w,t,1]
    late = tick >= LATE_TICK
    if enabled[w,t] == 1 and old >= 0 and dt < DWELL_TICKS:
        # Mechanism measure: the unchanged selector's proposal on this very
        # observation. It receives only the policy's masked observation summaries.
        wanted = choose_expert(base[w,t], float(tick)*0.005, context[w,t,0], context[w,t,1],
                               context[w,t,2], context[w,t,3], context[w,t,6], context[w,t,7],
                               context[w,t,4], context[w,t,5], cars[w,t,2]>=0.0, 0)
        if wanted != old:
            history[w,t,7] += 1
            if late:
                history[w,t,8] += 1
    a = actions[w,t]
    expert = experts[w,t]
    # Post-follow audit excludes hold, emergency yield and already completed
    # routes. This is an issued moving command, not an odometric measurement.
    if a < 0 or a > 9 or expert < 0 or (cmd[w,2*t] == 0.0 and cmd[w,2*t+1] == 0.0):
        return
    history[w,t,2] += 1
    previous_move = history[w,t,11]-1
    if late and ((a == 2 and previous_move == 8) or (a == 8 and previous_move == 2)):
        history[w,t,12] += 1
    history[w,t,11] = a+1
    if old == expert:
        return
    if old >= 0:
        if history[w,t,3] == 0 or dt < history[w,t,4]:
            history[w,t,4] = dt
        history[w,t,3] += 1
        if dt < DWELL_TICKS:
            history[w,t,5] += 1
        if late:
            history[w,t,6] += 1
    else:
        history[w,t,9] = expert+1
        history[w,t,10] = tick
    history[w,t,0] = expert+1
    history[w,t,1] = tick


class DwellPolicy(DevicePolicy):
    """Frozen controller with a GPU expert gate. enabled is a [world,team] int mask."""

    def __init__(self, nworld, policy_ids, weights, enabled, device=DEVICE):
        super().__init__(nworld, policy_ids, weights, device=device)
        if enabled.shape != self.policy_ids.shape or enabled.dtype != wp.int32 or enabled.device != self.dev:
            raise ValueError("The dwell mask must match the CUDA policy IDs")
        self.template_ids = self.policy_ids
        self.policy_ids = wp.empty_like(self.template_ids)
        self.enabled = enabled
        self.history = wp.zeros((nworld, 2, len(LEDGER)), dtype=int, device=self.dev)

    def reset(self):
        super().reset()
        if hasattr(self, "history"):
            self.history.zero_()

    def control(self, cars, pieces, ticks, cmd, golden=False, active=None):
        live = self.all_active if active is None else active
        grid = (self.n, 2)
        wp.launch(_gate, grid, [self.template_ids, self.enabled, ticks, self.history, int(golden),
                                self.policy_ids], device=self.dev)
        super().control(cars, pieces, ticks, cmd, golden=golden, active=live)
        if not golden:
            wp.launch(_acknowledge, grid, [self.template_ids, self.enabled, ticks, cars, self.context,
                      live, self.due, self.actions, self.expert_ids, cmd, self.history], device=self.dev)
        return cmd


class LiveDwellPolicy(LivePolicy):
    """Drop-in LivePolicy API; the 3 s intervention applies only to the onboard side."""

    def __init__(self, team, model=BASE_MODEL):
        super().__init__(team, model=model)
        if self.name not in MIX_NAMES:
            raise ValueError("Use an explicit switching model, normally the frozen best_switch.json")
        enabled = arr([[int(self.team == 0), int(self.team == 1)]])
        self.policy = DwellPolicy(1, self.policy.policy_ids, self.policy.weights, enabled, self.device)


@wp.kernel(enable_backward=False)
def _schedule(start: int, golden: int, model: int, opponents: wp.array(dtype=int),
              theta: wp.array(dtype=float), seeds: wp.array(dtype=int), ids: wp.array2d(dtype=int),
              weights: wp.array3d(dtype=float), mask: wp.array2d(dtype=int)):
    w,k = wp.tid()
    side = w%2
    block = wp.where(golden == 1, w//2, w//4)
    if k == 0:
        seeds[w] = 6507100+start+block//4+800000*golden
        ids[w,side] = model
        ids[w,1-side] = opponents[block%4]
        mask[w,side] = wp.where(golden == 0, (w//2)%2, 0)
        mask[w,1-side] = 0
    weights[w,side,k] = theta[k]
    weights[w,1-side,k] = 0.5


@wp.kernel(enable_backward=False)
def _reference_mask(active: wp.array(dtype=int), reference: wp.array(dtype=int)):
    w = wp.tid()
    reference[w] = wp.where((w//2)%2 == 0, active[w], 0)


@wp.kernel(enable_backward=False)
def _audit(live: wp.array(dtype=int), cmd: wp.array2d(dtype=float), ref_cmd: wp.array2d(dtype=float),
           route: wp.array4d(dtype=float), ref_route: wp.array4d(dtype=float),
           expert: wp.array2d(dtype=int), ref_expert: wp.array2d(dtype=int),
           action: wp.array2d(dtype=int), ref_action: wp.array2d(dtype=int),
           commits: wp.array2d(dtype=int), ref_commits: wp.array2d(dtype=int),
           phase: wp.array2d(dtype=int), ref_phase: wp.array2d(dtype=int), counts: wp.array3d(dtype=int)):
    w,s = wp.tid()
    if live[w] == 0:
        return
    counts[w,s,0] += 1
    bad = (action[w,s] != ref_action[w,s] or expert[w,s] != ref_expert[w,s]
           or commits[w,s] != ref_commits[w,s] or phase[w,s] != ref_phase[w,s])
    for d in range(2):
        if cmd[w,2*s+d] != ref_cmd[w,2*s+d]:
            bad = True
        for k in range(4):
            if route[w,s,k,d] != ref_route[w,s,k,d]:
                bad = True
    if bad:
        counts[w,s,1] += 1


def schedule(start, size, golden, model, opponents, weights):
    n = size*(8 if golden else 16)
    seeds, ids = empty(n, int), empty((n,2), int)
    params, mask = empty((n,2,K)), empty((n,2), int)
    launch(_schedule, (n,K), [start, int(golden), model, opponents, weights, seeds, ids, params, mask])
    return seeds, ids, params, mask


def regulation(seeds, ids, weights, mask):
    n = seeds.shape[0]
    arena = DeviceArena(seeds)
    policy = DwellPolicy(n, ids, weights, mask)
    reference = DevicePolicy(n, ids, weights, device=DEVICE)
    ref_cmd, ref_live = empty((n,4)), empty(n,int)
    audit = wp.zeros((n,2,2), dtype=int, device=DEVICE)
    for _ in range(arena.max_control_steps):
        cars, pieces = arena.observe()
        policy.control(cars, pieces, arena.ticks, arena.cmd, active=arena.active)
        launch(_reference_mask, n, [arena.active, ref_live])
        reference.control(cars, pieces, arena.ticks, ref_cmd, active=ref_live)
        launch(_audit, (n,2), [ref_live, arena.cmd, ref_cmd, policy.route, reference.route,
                               policy.expert_ids, reference.expert_ids, policy.actions, reference.actions,
                               policy.commits, reference.commits, policy.phase, reference.phase, audit])
        arena.step()
    return arena.finish(), policy.history, policy.expert_switches, policy.switches, policy.commits, audit


@wp.kernel(enable_backward=False)
def _collect(start: int, scores: wp.array2d(dtype=int), winner: wp.array(dtype=int),
             valid: wp.array(dtype=int), health: wp.array(dtype=int), stats: wp.array2d(dtype=int),
             gold_winner: wp.array(dtype=int), gold_valid: wp.array(dtype=int),
             gold_health: wp.array(dtype=int), gold_stats: wp.array2d(dtype=int),
             history: wp.array3d(dtype=int), expert_changes: wp.array2d(dtype=int),
             actions: wp.array2d(dtype=int), commits: wp.array2d(dtype=int),
             audit: wp.array3d(dtype=int), rows: wp.array2d(dtype=int)):
    w = wp.tid()
    t = w%2
    g = (w//4)*2+t
    extra = winner[w] < 0
    rows[w,0] = int(valid[w] != 0 and (not extra or gold_valid[g] != 0))
    rows[w,1] = wp.where(extra, gold_winner[g], winner[w])
    rows[w,2] = scores[w,0]
    rows[w,3] = scores[w,1]
    rows[w,4] = int(extra)
    rows[w,5] = wp.where(extra, gold_winner[g], -2)
    rows[w,6] = health[w]
    rows[w,7] = wp.where(extra, gold_health[g], 0)
    rows[w,8] = stats[w,0]
    rows[w,9] = wp.where(extra, gold_stats[g,0], 0)
    rows[w,10] = expert_changes[w,t]
    rows[w,11] = actions[w,t]
    rows[w,12] = commits[w,t]
    rows[w,13] = 6507100+start+w//16
    rows[w,14] = (w//4)%4
    rows[w,15] = t
    rows[w,16] = (w//2)%2
    rows[w,17] = audit[w,0,0]+audit[w,1,0]
    rows[w,18] = audit[w,0,1]+audit[w,1,1]
    for k in range(13):
        rows[w,19+k] = history[w,t,k]


@wp.kernel(enable_backward=False)
def _order(local: wp.array2d(dtype=int), rows: wp.array2d(dtype=int)):
    w,k = wp.tid()
    idx = ((local[w,16]*4+local[w,14])*12+local[w,13]-6507100)*2+local[w,15]
    rows[idx,k] = local[w,k]


@wp.kernel(enable_backward=False)
def _sum(rows: wp.array2d(dtype=int), sums: wp.array3d(dtype=int)):
    b, group = wp.tid()
    minimum = int(24001)
    for i in range(rows.shape[0]):
        if rows[i,16] != b or (group < 4 and rows[i,14] != group):
            continue
        valid = rows[i,0]
        winner = rows[i,1]
        t = rows[i,15]
        changed = rows[i,22] > 0
        sums[b,group,0] += 1
        sums[b,group,1] += valid
        sums[b,group,2] += valid*int(winner == t)
        sums[b,group,3] += valid*int(winner == 1-t)
        sums[b,group,4] += valid*int(winner == -1)
        sums[b,group,5] += 1-valid
        sums[b,group,6] += valid*rows[i,4]
        sums[b,group,7] += rows[i,21]
        sums[b,group,8] += rows[i,22]
        sums[b,group,9] += int(changed)
        if changed:
            minimum = wp.min(minimum, rows[i,23])
        sums[b,group,11] += rows[i,24]
        sums[b,group,12] += rows[i,25]
        sums[b,group,13] += rows[i,26]
        sums[b,group,14] += rows[i,27]
        sums[b,group,15] += rows[i,31]
        sums[b,group,16] += rows[i,17]
        sums[b,group,17] += rows[i,18]
        sums[b,group,18] += rows[i,10]
        sums[b,group,19] += int(rows[i,21]>0)
    sums[b,group,10] = wp.where(minimum == 24001, -1, minimum)


def batch(start, size, model, opponents, weights):
    r, ledger, experts, actions, commits, audit = regulation(*schedule(start,size,False,model,opponents,weights))
    gs, gi, gw, _ = schedule(start,size,True,model,opponents,weights)
    gold = terminal(gs, gi, gw, True, 400)[0]
    rows = empty((size*16,len(COLUMNS)),int)
    launch(_collect, size*16, [start,r["score"],r["winner"],r["valid"],r["health"],r["stats"],
           gold["winner"],gold["valid"],gold["health"],gold["stats"],ledger,experts,actions,commits,audit,rows])
    return rows


def run(run_dir, batch_layouts):
    model_path = run_dir/"best_switch.json"
    name, params = read_model(model_path)
    spec = json.loads(model_path.read_text(encoding="utf8"))
    source = digests()
    if name not in MIX_NAMES or not spec.get("selected_before_blind") or spec["source_sha256"] != source:
        raise ValueError("Expected the frozen explicit switcher and its original rules and policy sources")
    out = run_dir/"dwell_trial"
    out.mkdir(exist_ok=True)
    manifest = dict(protocol="One fixed 3.0-second dwell after initial or changed moving expert. Same expert replans never extend it. Wait and safety yields never acknowledge it. Gold uses original model in both arms.",
                    first_seed=FIRST, layouts=LAYOUTS, gold_seed_offset=800000, opponents=list(OPPONENTS),
                    branches=list(BRANCHES), games=192, batch_layouts=batch_layouts, dwell_ticks=600,
                    late_window_seconds=[106,120], model_name=name, model_selection_row=spec["selection_row"],
                    model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), source_sha256=source,
                    trial_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), model_weights=params,
                    opponent_weights="neutral 0.5 in both arms", policy_names=list(POLICY_NAMES), columns=list(COLUMNS),
                    points="win 1, loss 0, unresolved mass 0.5. Valid outcomes in both arms and both colors required for each opponent/layout contrast.",
                    bootstrap="2048 resamples of the 12 complete layout clusters, retaining both colors and all opponents; empirical 95% interval.",
                    rows="branch, opponent, layout, candidate color (red=0, white=1); winning color=-1 unresolved. Only used golden contests contribute to match outcomes.",
                    moving_route="An actual route commit followed immediately by a nonzero velocity command for actions return through search (0..9); physical wheel travel is not measured.",
                    closing_oscillation="Consecutive qualifying moving routes clear/scout or scout/clear, with second commit in [106,120).",
                    baseline_audit="Replay same local observations before every physics step with an independent unmodified DevicePolicy. Compare both sides' exact float commands, four route points, phase, maneuver, expert and commit count.",
                    reference="https://www.cs.cmu.edu/~mmv/papers/05STP-IEEE.pdf#page=19")
    manifest_path = out/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf8")) != manifest:
        raise ValueError("Saved run has a different protocol, source revision, batching or model")
    atomic_json(manifest_path,manifest)
    rivals, weights = arr([POLICY_ID[n] for n in OPPONENTS]), arr(params,float)
    rows = empty((192,len(COLUMNS)),int)
    start_time = time.monotonic()
    for start in range(0,LAYOUTS,batch_layouts):
        n = min(batch_layouts, LAYOUTS-start)
        path = out/f"layouts_{FIRST+start}_{n}.npy"
        if path.exists():
            archived = np.load(path,allow_pickle=False)
            if archived.dtype != np.int32 or archived.shape != (16*n,len(COLUMNS)):
                raise ValueError(f"Unexpected checkpoint format in {path}")
            local = arr(archived)
        else:
            local = batch(start,n,POLICY_ID[name],rivals,weights)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,local.numpy(),allow_pickle=False)
            tmp.replace(path)
        launch(_order,local.shape,[local,rows])
        print(f"{16*(start+n)}/192 dwell matches, {time.monotonic()-start_time:.1f} s",flush=True)
    sums = wp.zeros((2,5,len(TOTALS)),dtype=int,device=DEVICE)
    launch(_sum,(2,5),[rows,sums])
    counts = sums.numpy().tolist()
    groups = {}
    for group, label in enumerate((*OPPONENTS,"all")):
        first,last = (0,4) if group == 4 else (group,group+1)
        groups[label] = dict(dwell_minus_original=interval(rows,LAYOUTS,4,first,last,1,0),
                             branches={b:dict(zip(TOTALS,counts[i][group])) for i,b in enumerate(BRANCHES)})
    baseline = groups["all"]["branches"]["original"]
    candidate = groups["all"]["branches"]["dwell_3s"]
    audit = dict(baseline_expected_side_ticks=96*2*800,
                 baseline_observed_side_ticks=baseline["reference_side_ticks"],
                 baseline_mismatches=baseline["reference_mismatching_side_ticks"],
                 dwell_interval_violations=candidate["sub_3s_changes"])
    passed = (audit["baseline_observed_side_ticks"]==audit["baseline_expected_side_ticks"]
              and audit["baseline_mismatches"] == 0 and audit["dwell_interval_violations"] == 0)
    atomic_json(out/"summary.json",dict(model=name,primary="all.dwell_minus_original",
                paired_layout_draws=BOOT,groups=groups,audit=audit,audit_passed=passed))
    atomic_json(out/"matches.json",dict(columns=COLUMNS,rows=rows.numpy().tolist()))
    print(json.dumps(groups["all"],indent=2),flush=True)
    if not passed:
        raise RuntimeError(f"Dwell interval or reference-trajectory audit failed: {audit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run",type=Path,default=BASE_MODEL.parent)
    parser.add_argument("--batch-layouts",type=int,default=3)
    args = parser.parse_args()
    if not 1 <= args.batch_layouts <= LAYOUTS:
        parser.error("Choose between one and twelve layouts per device batch")
    if not wp.is_cuda_available():
        raise RuntimeError("A CUDA device is required")
    with wp.ScopedDevice(DEVICE):
        run(args.run,args.batch_layouts)
