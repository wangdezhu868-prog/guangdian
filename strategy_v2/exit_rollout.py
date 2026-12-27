"""Paired CUDA suffix rollouts. All policies share the BR2 guard prefix and gold board."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.closing import ClosingSkills
from strategy_v2.exit_control import _observe, _raid, FEATURES, TIMES, STEPS
from strategy_v2.match_runner import _merge_decisions, build_obs_gpu
from strategy_v2.paired_review import MODELS, ROOT, MatchRunner, save, protocol
from strategy_v2.strategy_trials import RIVALS


class Branches(MatchRunner):
    def prepare(self, args):
        seeds, assignments, roles, slots = [], [], [], {}
        for opp in args.opponents:
            mode = {"mirror": "guard", "defender": "bank8"}.get(opp, "base")
            for seed in range(args.seed, args.seed + args.layouts):
                for s in (0, 1):
                    pair = ["nn:" + str(MODELS["br2"]), RIVALS[opp]][::1-2*s]
                    for j, name in enumerate(pair):
                        if name.startswith("nn:"):
                            slots.setdefault(name[3:], []).append((len(seeds), j))
                            pair[j] = None
                    roles.append(tuple(pair))
                    assignments.append(("after20_bank4", mode)[::1-2*s])
                    seeds.append(seed)
        self.arena.reset(seeds, golden=False, lidar_opponent=True,
                         dr_config=DomainRandomizationConfig() if args.dr else None, dr_seed=3843)
        self.belief.reset()
        self.opp_model.reset()
        self.skills = ClosingSkills(self.n)
        self.skills.configure(assignments)
        self.skills.reset()
        self.switcher.configure(roles)
        self._v2_mask_buf.fill_(1)
        self.nets = [(self._get_nn(key), tuple(torch.tensor(idx, device=self.device).T.unbind()),
                      self._get_nn(key).init_hidden(len(idx), device=self.device)) for key, idx in slots.items()]
        self.decisions = []
        self.mem = wp.zeros((self.n, 12), dtype=float, device=self.dev)
        self.x = wp.zeros((self.n, len(FEATURES)), dtype=float, device=self.dev)
        self.allowed = wp.zeros(self.n, dtype=int, device=self.dev)
        self.flags = wp.zeros((self.n, 3), dtype=int, device=self.dev)
        self.idx = torch.arange(self.n, device=self.device)
        self.side = self.idx % 2
        self.order = torch.stack([self.side, 1 - self.side], 1)

    def checkpoint(self):
        a = self.arena
        # Preserve mutable state in place. The MJWarp graph holds pointers to it.
        arrays = [self.mem, self.x, self.allowed, self.flags]
        for obj in (a, self.belief, self.opp_model, self.switcher):
            arrays.extend(v for v in vars(obj).values() if isinstance(v, wp.array))
        arrays.extend(v for k, v in vars(self.skills).items()
                      if k.startswith("exec_") or k in ("state", "switch_counts", "skill_usage"))
        for k in ("qpos", "qvel", "qacc", "qacc_warmstart", "time", "overflow"):
            v = getattr(a.data, k, None)
            if isinstance(v, wp.array):
                arrays.append(v)
        return [(v, wp.clone(v)) for v in arrays], [(h, h.clone()) for _, _, h in self.nets]

    def restore(self, t, snap):
        assert t % 2 == 0  # next macro tick rebuilds decisions
        for dst, src in snap[0]:
            wp.copy(dst, src)
        for dst, src in snap[1]:
            dst.copy_(src)
        self.arena._controls, self.arena._observed, self.arena._ended = t, t-1, False

    def tick(self, t, release=0):
        a, b, sw = self.arena, self.skills, self.switcher
        cars, dets, _, _ = a.observe()
        a.cmd.zero_()
        tracks, sums = self.belief.update(cars, dets, a.ticks, a.active)
        post, kin = self.opp_model.update(cars, sums, a.active)
        b.evaluate(cars, tracks, sums, kin, a.ticks, a.active, golden=False)
        sw.select(a.active, a.ticks, False, sums, post, b)
        macro = t % 2 == 0
        if macro:
            build_obs_gpu(cars, sums, post, kin, b, a.ticks, False, self.obs_gpu, self.mask_gpu)
            self.decisions.clear()
            for model, slots, h in self.nets:
                sk, tm, _, _, _, hnew = model.act(wp.to_torch(self.obs_gpu)[slots],
                    wp.to_torch(self.mask_gpu)[slots], h, deterministic=True)
                h.copy_(hnew)
                self.decisions.append((slots, sk.int(), tm.int()))
        _merge_decisions(wp.to_torch(self._chosen_buf), wp.to_torch(self._switch_buf),
                         wp.to_torch(sw.chosen_skill), wp.to_torch(sw.do_switch), self.decisions, macro)
        wp.launch(_observe, self.n, [cars, kin, sums, post, b.state, a.active, t*.15, self.mem,
                                     self.x, self.allowed], device=self.dev)
        wp.launch(_raid, self.n, [cars, kin, t*.15, release, self.allowed, b.state, self.flags,
                  b.exec_skill, b.exec_phase, b.exec_meta, b.best_aff, b.best_route, b.best_pphase,
                  self._chosen_buf, self._switch_buf], device=self.dev)
        b.execute(cars, kin, a.ticks, a.active, self._v2_mask_buf, self._chosen_buf, self._switch_buf, a.cmd)
        a.step()

    def end(self, gold):
        a = self.arena
        a.finish()
        w = wp.to_torch(a.winner)
        gw = torch.tensor(gold["winner"], device=self.device)
        valid = wp.to_torch(a.valid).bool() & ((w >= 0) | torch.tensor(gold["valid"], device=self.device).bool())
        final = torch.where(w >= 0, w, gw)
        points = torch.where(valid, torch.where(final < 0, .5, (final == self.side).float()), -1.)
        return dict(points=points, score=wp.to_torch(a.score).gather(1, self.order),
                    health=wp.to_torch(a.health).clone(), risk=wp.to_torch(a.foul_counts)[self.idx, self.side],
                    reached=wp.to_torch(self.flags)[:, 1].clone(), cleared=wp.to_torch(self.flags)[:, 2].clone())

    @torch.no_grad()
    def run(self, args, gold):
        self.prepare(args)
        a = self.arena
        start = monotonic()
        snaps, features, eligible, before = {}, [], [], []
        for t in range(a.max_control_steps):
            if t in STEPS:
                snaps[t] = self.checkpoint()
                before.append(wp.to_torch(a.live_score).gather(1, self.order))
            self.tick(t)
            if t in STEPS:
                features.append(wp.to_torch(self.x).clone())
                eligible.append(wp.to_torch(self.allowed).clone())
        base = self.end(gold)
        results = {key: [v] for key, v in base.items()}
        shadow = []
        print(args.out, "eligible", torch.stack(eligible).sum(1).tolist(), round(monotonic()-start,1), "s")
        for i, t in enumerate(STEPS):
            self.restore(t, snaps.pop(t))
            self.tick(t, 1)
            if not (torch.equal(wp.to_torch(self.x), features[i]) and
                    torch.equal(wp.to_torch(self.flags)[:, 0], eligible[i])):
                raise RuntimeError(f"Observation or eligibility changed on restore at {t}")
            for j in range(t+1, a.max_control_steps):
                self.tick(j)
            branch = self.end(gold)
            take = eligible[i].bool()
            shadow.append(int(((branch["score"] != base["score"]).any(1) & ~take).sum()))
            for key, v in branch.items():
                results[key].append(torch.where(take.view(-1, *([1]*(v.ndim-1))), v, base[key]))
            print(TIMES[i], "shadow score mismatches", shadow[-1], round(monotonic()-start,1), "s")
        results.update(features=features, eligible=eligible, before=before)
        return dict(shadow_disagreements=shadow, **{k: torch.stack(v).tolist() for k,v in results.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--layouts", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--opponents", nargs="+", choices=sorted(set(RIVALS)-{"legacy"}), required=True)
    p.add_argument("--dr", action="store_true")
    args = p.parse_args()
    if args.layouts < 1 or len(set(args.opponents)) != len(args.opponents):
        p.error("Invalid layouts or opponents")
    src = args.out.with_name(args.out.name + "_gold")
    setup = json.loads((src / "manifest.json").read_text("utf8"))
    gold_file = src / "ppo.json"
    expected = dict(first_seed=args.seed, layouts=args.layouts, opponents=args.opponents, dr=args.dr,
                    golden=True, models=["ppo"], batch=1, gold_offset=800000, shared_localization=True)
    if any(setup[k] != v for k,v in expected.items()):
        raise ValueError("Wrong gold data")
    if any(sha256((ROOT.parent/name).read_bytes()).hexdigest() != sig for name,sig in setup["sha256"].items()):
        raise ValueError("Gold source hash mismatch")
    setup.update(times=TIMES, features=FEATURES, models=["after20_bank4"], golden=False,
                 gold_sha256=sha256(gold_file.read_bytes()).hexdigest(), device=torch.cuda.get_device_name(),
                 order="Opponent, layout, candidate red/white. Scores own, rival.",
                 primary="Points after fresh PPO gold. Static vs first triggered exit.")
    for path in (Path(__file__), ROOT / "exit_control.py"):
        setup["sha256"][path.relative_to(ROOT.parent).as_posix()] = sha256(path.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out / "manifest.json"
    if dst.exists() and json.loads(dst.read_text("utf8")) != json.loads(json.dumps(setup)):
        raise ValueError("Protocol changed, use a new folder")
    if (args.out / "outcomes.json").exists():
        return
    runner = Branches(args.layouts * len(args.opponents) * 2, shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
        results = runner.run(args, json.loads(gold_file.read_text("utf8")))
    save(dst, setup)
    save(args.out / "outcomes.json", results)


if __name__ == "__main__":
    main()
