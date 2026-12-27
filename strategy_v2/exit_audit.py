"""Fresh full-policy CUDA checks, including a second static replay from 90 seconds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from strategy_v2.exit_control import STEPS, TIMES, FEATURES, _raid
from strategy_v2.exit_gates import trigger, validate
from strategy_v2.exit_rollout import Branches
from strategy_v2.exit_stats import _comparison, _count
from strategy_v2.paired_review import ROOT, save


def lane_free(x):
    # Rival inside our goal approach, or slow inside their approach (<=130 mm/s).
    return (x[6] < .5) & ((x[7] < .5) | (x[11] > .20))


class Audit(Branches):
    def filter_action(self, cars, kin, ticks, active, mask, chosen, switch, cmd):
        """Run the learned gate on live observations *inside* each simulated match."""
        if self.step_id in STEPS and self.mode in ("online", "lane"):
            x = wp.to_torch(self.x).double().T
            fire = trigger(self.gate, x, self.weights)
            ok = wp.to_torch(self.allowed)
            if self.mode == "lane":
                self.veto |= fire & ok.bool() & ~lane_free(x)
                fire = fire & lane_free(x)
            ok.mul_(fire.int())
            self.depart[ok.bool()] = self.step_id
            # Only newly departing cars need an override. Existing raids have
            # already chosen their next action inside Branches.tick().
            self.new_flags.zero_()
            b = self.skills
            wp.launch(_raid, self.n, [cars, kin, self.step_id*.15, 1, self.allowed, b.state,
                      self.new_flags, b.exec_skill, b.exec_phase, b.exec_meta, b.best_aff,
                      b.best_route, b.best_pphase, chosen, switch], device=self.dev)
            wp.to_torch(self.flags).bitwise_or_(wp.to_torch(self.new_flags))
        return self.forward(cars, kin, ticks, active, mask, chosen, switch, cmd)

    @torch.no_grad()
    def verify(self, args, gold, gate, weights):
        self.prepare(args)
        self.gate, self.weights = gate, weights
        self.new_flags = wp.zeros_like(self.flags)
        self.depart = torch.zeros_like(self.idx)
        self.veto = torch.zeros_like(self.idx, dtype=torch.bool)
        self.forward = self.skills.execute
        self.skills.execute = self.filter_action
        start = monotonic()
        for i in range(STEPS[0]):
            self.step_id = i
            self.tick(i)
        snap = self.checkpoint()
        raw, report = {}, {}
        for mode in ("static", "replay", "online", "lane"):
            if mode != "static":
                self.restore(STEPS[0], snap)
            self.veto.zero_()
            self.depart.zero_()
            self.mode = mode
            for i in range(STEPS[0], self.arena.max_control_steps):
                self.step_id = i
                self.tick(i)
            d = self.end(gold)
            d.update(row=self.depart.clone(), veto=self.veto.clone())
            raw[mode] = {k:v.tolist() for k,v in d.items()}
            p = d["points"].masked_fill(d["points"] < 0, torch.nan)
            own, rival = d["score"].unbind(1)
            d.update(points=p, contact=(d["risk"] > 0).any(1),
                     reg=(.5 + .5*torch.sign(own-rival)).masked_fill(~p.isfinite(), torch.nan))
            out = report[mode] = _count(p)
            out.update(exits=int((d["row"]>0).sum()), vetoes=int(self.veto.sum()),
                       contact_games=int(d["contact"].sum()), reached=int(d["reached"].sum()),
                       cleared=int(d["cleared"].sum()), risk=d["risk"].sum(0).tolist())
            if mode == "static":
                baseline = d
            else:
                out["vs_static"] = _comparison(d, baseline, args.layouts)
                out["score_mismatch"] = int((d["score"] != baseline["score"]).any(1).sum())
                out["vs_static_if_no_exit_copied"] = _comparison(
                    {k: torch.where(d["row"] > 0, d[k], baseline[k])
                     for k in ("points", "reg", "contact", "row")}, baseline, args.layouts)
            if mode == "online":
                online = d
            elif mode == "lane":
                out["vs_online"] = _comparison(d, online, args.layouts)
            print(args.out.name, mode, out["pct"], out["exits"], out["contact_games"],
                  round(monotonic()-start,1), "s")
        return raw, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.parent
    src = root / (args.out.name + "_gold")
    meta = json.loads((src / "manifest.json").read_text("utf8"))
    config = json.loads((root / "selection.json").read_text("utf8"))
    file = root / "weights.json"
    weights = json.loads(file.read_text("utf8"))
    validate(config["gate"], weights)
    if (not meta["golden"] or meta["models"] != ["ppo"] or meta["batch"] != 1 or
            config["weights_sha256"] != sha256(file.read_bytes()).hexdigest() or
            tuple(weights["features"]) != FEATURES or tuple(weights["times"]) != TIMES):
        raise ValueError("Incompatible controls")
    args.seed, args.layouts, args.opponents, args.dr = (meta[k] for k in ("first_seed", "layouts", "opponents", "dr"))
    for name, digest in meta["sha256"].items():
        if sha256((ROOT.parent / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    for name, digest in config["code"].items():
        if sha256((ROOT / (name+".py")).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    for name in ("exit_control", "exit_rollout", "exit_audit", *config["code"]):
        key = "strategy_v2/"+name+".py"
        meta["sha256"][key] = sha256((ROOT.parent / key).read_bytes()).hexdigest()
    meta.update(golden=False, gate=config["gate"], weights_sha256=config["weights_sha256"],
                models=["static", "replay", "online", "lane"], primary="Raw online vs static, no substitution",
                gold_sha256=sha256((src / "ppo.json").read_bytes()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "summary.json").exists():
        raise FileExistsError(args.out)
    runner = Audit(2*args.layouts*len(args.opponents), shared_localization=True)
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
        raw, report = runner.verify(args, json.loads((src/"ppo.json").read_text("utf8")),
                                    config["gate"], weights)
    save(args.out / "manifest.json", meta)
    save(args.out / "raw.json", raw)
    save(args.out / "summary.json", report)


if __name__ == "__main__":
    main()
