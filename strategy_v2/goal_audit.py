"""Read-only CUDA audit of regulation goal entries and exits.

The policy sees the normal observation. Exact identities, scores and geometry
are recorded on the simulation stream and used only after the period ends.
"""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path

import torch
import warp as wp

from strategy_v2.paired_review import MODELS, RESULTS, MatchRunner, protocol, save
from strategy_v2.portable.skills import SKILL_NAMES
from win_lab.warp_match import CONTROL_S


ZONES = ("in_goal", "short_wall_line", "field_side", "upper_side", "lower_side", "corner")
PROXIMITY = ("neither_near", "own_near", "rival_near", "both_near")


def zones(x, y, side):
    """Exact float32 boundaries from win_lab.device_arena._scoring, in metres."""
    back = torch.where(side == 0, x <= .0335, x >= 2.9665)
    front = torch.where(side == 0, x >= .3665, x <= 2.6335)
    top, bottom = y <= .7335, y >= 1.2665
    code = back.long() + front.long() * 2 + top.long() * 3 + bottom.long() * 4
    return torch.where((back | front) & (top | bottom), 5, code)


class _Tape:
    def __init__(self, runner):
        self.base = runner.arena
        self.skills = runner.skills
        self.count = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def step(self):
        if not self.count:
            if self.golden:
                raise ValueError("Audit one regulation period at a time")
            self.q = wp.to_torch(self.data.qpos)
            self.live = wp.to_torch(self.live_score)
            self.active_skill = wp.to_torch(self.skills.exec_skill)
            n = self.max_control_steps
            self.pos = self.q.new_empty((n + 2, *self.q.shape))
            self.scores = self.live.new_empty((n, *self.live.shape))
            self.actions = self.active_skill.new_empty((n, *self.active_skill.shape))
            self.pos[0].copy_(self.q)
        self.actions[self.count].copy_(self.active_skill)
        self.base.step()
        self.scores[self.count].copy_(self.live)
        self.count += 1
        self.pos[self.count].copy_(self.q)

    def finish(self):
        result = self.base.finish()
        self.pos[-1].copy_(wp.to_torch(result["settled_q"]))
        return result


@contextmanager
def audit(runner):
    """Wrap one runner._run_period(..., golden=False), restoring even on error."""
    tape = _Tape(runner)
    runner.arena = tape
    try:
        yield tape
    finally:
        runner.arena = tape.base


def _count_by(codes, include, labels):
    counts = torch.bincount(codes[include].long(), minlength=len(labels))
    return dict(zip(labels, counts.tolist()))


def _events(zone, track, cars, actions, eligible, side, value, steps):
    # Record both edges of every positive interval, including transition to
    # the settled board. The initial layout has no pieces in a goal.
    inside = zone == 0
    changed = (inside[1:] != inside[:-1]) & eligible
    t, w, i = torch.where(changed)
    entering = inside[t + 1, w, i]
    ids = side[w]
    previous, current = track[t, w, i], track[t + 1, w, i]
    # Exact disc to axis-aligned square distance at the two samples bracketing
    # each event. 3 mm allowance is diagnostic. Proximity does not imply intent,
    # direct contact, or which car caused a chain push.
    def clearance(frame):
        delta = (cars[frame, w] - track[frame, w, i, None]).abs()
        return torch.linalg.vector_norm((delta - .150).clamp_min(0), dim=-1) - .0335

    gap = torch.minimum(clearance(t), clearance(t + 1))
    own = gap.gather(1, ids[:, None]).flatten()
    rival = gap.gather(1, (1 - ids)[:, None]).flatten()
    proximity = (own <= .003).long() + 2 * (rival <= .003).long()
    last_exit = torch.where(inside[:-1] & changed, torch.arange(steps + 1, device=zone.device)[:, None, None], -1).amax(0)
    last = (~entering) & (last_exit[w, i] == t) & ~inside[-1, w, i]
    boundary = torch.where(entering, zone[t, w, i], zone[t + 1, w, i])
    skill = actions[t.clamp_max(steps - 1), w, ids]
    indices = torch.stack([w, i, t + 1, entering, boundary, proximity, last, skill, value[w, i]], 1).tolist()
    coords = (1000 * torch.cat([previous, current, track[-1, w, i], own[:, None], rival[:, None]], 1)).tolist()
    events = []
    for (world, disc, frame, arrival, edge, near, final_loss, sk, points), xy in zip(indices, coords):
        xy = [round(v, 4) for v in xy]
        events.append(dict(
            world=world, disc=disc, value=points, event="entry" if arrival else "exit",
            sample=frame, time_s=round(frame * CONTROL_S, 3) if frame <= steps else None,
            at_settlement=frame > steps, boundary=ZONES[edge], proximity=PROXIMITY[near],
            last_exit_of_lost_disc=bool(final_loss),
            own_skill=SKILL_NAMES[sk] if 0 <= sk < len(SKILL_NAMES) and frame <= steps else None,
            before_mm=xy[:2], after_mm=xy[2:4], settled_mm=xy[4:6],
            min_sampled_clearance_mm=xy[6:],
        ))
    return events, w, last, boundary, proximity


@torch.no_grad()
def report(tape, result, seeds, sides):
    """Return (summary, games, events) for the nominated candidate in each world."""
    wp.synchronize_device(tape.dev)
    device = tape.pos.device
    if device.type != "cuda" or tape.count != tape.max_control_steps:
        raise ValueError("Complete one CUDA regulation period first")
    n = tape.pos.shape[1]
    if len(sides) != n or len(seeds) != n or any(s not in (0, 1) for s in sides):
        raise ValueError("Supply one seed and one candidate side per world")
    side = torch.tensor(sides, device=device, dtype=torch.long)
    w = torch.arange(n, device=device)
    valid = torch.as_tensor(result["valid"], device=device).bool()
    colors = torch.as_tensor(result["disc_colors"], device=device) - 1
    values = torch.as_tensor(result["disc_values"], device=device)
    score = torch.as_tensor(result["score"], device=device)
    cars = tape.pos[:, :, :4].reshape(len(tape.pos), n, 2, 2)
    track = tape.pos[:, :, 4:].reshape(len(tape.pos), n, -1, 3)[..., :2]
    zone = zones(track[..., 0], track[..., 1], colors)
    inside = zone == 0
    check = torch.stack([(inside * (colors == s) * values).sum(-1) for s in (0, 1)], dim=-1)
    if (inside[0] & valid[:, None]).any() or not torch.equal(check[1:-1, valid], tape.scores[:, valid]) or not torch.equal(check[-1, valid], score[valid]):
        raise ValueError("Geometry reconstructed a different score from the referee")
    eligible = (colors == side[:, None]) & valid[:, None]
    reached = eligible & inside[:-1].any(0)
    lost = reached & ~inside[-1]
    zero = valid & (score[w, side] == 0)
    events, worlds, last, edge, near = _events(
        zone, track, cars, tape.actions, eligible, side, values, tape.count,
    )
    select = last & zero[worlds]
    if int(select.sum()) != int((lost & zero[:, None]).sum()):
        raise AssertionError("Missing final exit")
    own_scores = check[1:-1, w, side]
    summary = dict(
        scheduled=n, valid=int(valid.sum()), zero_final=int(zero.sum()),
        zero_zero=int(((score == 0).all(1) & valid).sum()),
        zero_after_own_entry=int((zero & reached.any(1)).sum()),
        zero_never_scored=int((zero & ~reached.any(1)).sum()),
        zero_scored_in_last_15s=int((zero & (own_scores[-100:] > 0).any(0)).sum()),
        zero_lost_at_settlement=int((zero & (own_scores[-1] > 0)).sum()),
        lost_discs_in_zero_games=int(select.sum()),
        zero_last_exit_boundary=_count_by(edge, select, ZONES),
        zero_last_exit_proximity=_count_by(near, select, PROXIMITY),
        zero_lost_final_zone=_count_by(zone[-1], lost & zero[:, None], ZONES),
        zero_with_lost_disc_on_short_wall=int(((lost & (zone[-1] == 1)).any(1) & zero).sum()),
        all_final_own_disc_zones=_count_by(zone[-1], eligible, ZONES),
        ever_entered_discs=int(reached.sum()), lost_discs=int(lost.sum()),
        all_last_exit_boundary=_count_by(edge, last, ZONES),
    )
    games = []
    rows = torch.stack([side, valid, score[w, side], score[w, 1-side], own_scores.amax(0),
                        own_scores[-1], reached.sum(1), lost.sum(1), (lost & (zone[-1] == 1)).sum(1)], 1)
    for k, row in enumerate(rows.tolist()):
        s, ok, own, opp, peak, horn, seen, missing, wall = row
        games.append(dict(world=k, seed=int(seeds[k]), candidate_side=("red", "white")[s],
                          valid=bool(ok), health=int(result["health"][k]),
                          settled_score=[own, opp] if ok else None, peak=peak if ok else None,
                          at_horn=horn if ok else None, reached=seen, lost=missing, lost_on_wall=wall))
    return summary, games, events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RESULTS / "goal_audit")
    p.add_argument("--seed", type=int, default=8791000)
    p.add_argument("--layouts", type=int, default=12)
    p.add_argument("--candidate", default="br2")
    p.add_argument("--opponents", nargs="+", default=["v2_stage_buzzer", "br3"])
    p.add_argument("--camera", action="store_true", help="Candidate uses camera-only tracking")
    a = p.parse_args()
    if a.layouts < 1 or (a.out.exists() and any(a.out.iterdir())):
        p.error("Use a positive layout count and an empty output directory")

    def spec(name):
        if name in MODELS:
            return ("bpr:" if name == "bpr" else "nn:") + str(MODELS[name])
        return name

    pairs, seeds, flags, opponents = [], [], [], []
    for opp in a.opponents:
        for seed in range(a.seed, a.seed + a.layouts):
            pairs.extend([(spec(a.candidate), spec(opp)), (spec(opp), spec(a.candidate))])
            flags.extend([(not a.camera, True), (True, not a.camera)])
            seeds.extend([seed, seed])
            opponents.extend([opp, opp])
    a.out.mkdir(parents=True, exist_ok=True)
    base = protocol()
    base["sha256"]["strategy_v2/goal_audit.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save(a.out / "manifest.json", dict(
        device=base["device"], sha256=base["sha256"], shared_localization=True,
        layouts=a.layouts, first_seed=a.seed, opponents=a.opponents, opponent_lidar=True,
        candidate=a.candidate, candidate_lidar=not a.camera, regulation_only=True,
        sampling_s=CONTROL_S, geometry="Strict float32 referee boundaries. One last exit per lost own disc.",
        scope="Zero means candidate finished at zero, including losses. Invalid worlds excluded.",
        proximity="A car within 3 mm of the disc at either endpoint. Association only, no causal attribution.",
        scores="Candidate first. Events refer to world in games.json. Settlement has no assigned time.",
    ))
    runner = MatchRunner(len(seeds), shared_localization=True)
    with audit(runner) as tape:
        result = runner._run_period(seeds, pairs, golden=False, lidar_opponent=flags)
    summary, games, events = report(tape, result, seeds, [0, 1] * (len(seeds) // 2))
    for game, opp in zip(games, opponents):
        game["opponent"] = opp
    for name, data in (("games", games), ("events", events), ("summary", summary)):
        save(a.out / f"{name}.json", data)
    print(summary)


if __name__ == "__main__":
    main()
