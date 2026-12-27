"""Unified GPU parallel match runner supporting arbitrary head-to-head matchups
between legacy win_lab baselines, Stage 1 V2 switchers/specialists, Stage 2
GRU-PPO checkpoints, and Stage 3 PSRO x Deep BPR+ meta-controllers.
"""
import json
from pathlib import Path
import numpy as np
import torch
import warp as wp

from strategy_v2.arena_v2 import ArenaV2, DomainRandomizationConfig
from strategy_v2.belief import BeliefStateGPU
from strategy_v2.hysteresis_switcher import HysteresisSwitcherGPU, V2_MODE_ID
from strategy_v2.legacy_adapter import LegacyAgentPool
from strategy_v2.obs_builder import OBS_DIM, build_obs_gpu
from strategy_v2.opponent_model import ARCHETYPES, OpponentModelGPU
from strategy_v2.portable.bundle import resolve_member_path
from strategy_v2.policy_net import load_checkpoint
from strategy_v2.skills import N_SKILLS, SkillLibraryGPU


class _BPRPortfolioGPU:
    """Runs PSRO x Deep BPR+ online portfolio selection on GPU for assigned (world, side) slots."""

    def __init__(self, bundle_path: str, device: str = "cuda:0"):
        self.device = device
        spec = json.loads(Path(bundle_path).read_text(encoding="utf8"))
        self.spec = spec
        if tuple(spec["archetypes"]) != tuple(ARCHETYPES):
            raise ValueError("BPR opponent feature order differs from this controller")
        mapping = spec["archetype_best_member"]
        self.fallback_idx = int(spec.get("robust_member_idx", 0))
        size = len(spec["portfolio_entries"])
        if len(mapping) != len(ARCHETYPES) or any(not 0 <= i < size for i in [*mapping, self.fallback_idx]):
            raise ValueError("BPR member index out of range or missing archetype")
        self.archetype_best = torch.tensor(mapping, dtype=torch.long, device=device)
        self.exploit_thresh = float(spec.get("exploit_threshold", 0.50))
        self.models = []
        for entry in spec["portfolio_entries"]:
            if entry["kind"] == "nn":
                ckpt = resolve_member_path(bundle_path, entry, "path")
                pol, _ = load_checkpoint(ckpt, device=device)
                self.models.append(pol)
            elif entry["kind"] == "v2_mode" and entry["mode"] == "v2_hysteresis":
                self.models.append(None)
            else:
                raise ValueError(f"Unsupported portfolio member: {entry.get('name')}")

    def reset(self, n_slots: int):
        self.h_states = {
            m: pol.init_hidden(n_slots, device=self.device)
            for m, pol in enumerate(self.models)
            if pol is not None
        }
        self.active_member = torch.full((n_slots,), self.fallback_idx, device=self.device, dtype=torch.long)
        self.last_switch_t = torch.full((n_slots,), -10.0, device=self.device)
        self.member_ticks = torch.zeros((n_slots, len(self.models)), device=self.device, dtype=torch.long)
        self.member_changes = torch.zeros(n_slots, device=self.device, dtype=torch.long)
        self.exploit_ticks = torch.zeros((n_slots, len(ARCHETYPES)), device=self.device, dtype=torch.long)

    @torch.no_grad()
    def act_batch(self, obs, mask, posterior, alert, now_s, fallback_skills, fallback_sw):
        # Every member consumes every macro observation, even while another one drives.
        skills, terms = [], []
        for m, pol in enumerate(self.models):
            if pol is None:
                sk, tm = fallback_skills, fallback_sw
            else:
                sk, tm, _, _, _, self.h_states[m] = pol.act(
                    obs, mask, self.h_states[m], deterministic=True
                )
            skills.append(sk)
            terms.append(tm)
        confidence, top = posterior.max(dim=1)
        exploit = (confidence >= self.exploit_thresh) & (alert < 0.45)
        self.exploit_ticks.scatter_add_(1, top[:, None], exploit[:, None].long())
        target = torch.where(exploit, self.archetype_best[top], self.fallback_idx)
        change = (target != self.active_member) & (now_s - self.last_switch_t >= 4.0)
        if now_s > 0.0:
            self.member_changes += change
        self.active_member = torch.where(change, target, self.active_member)
        self.last_switch_t = torch.where(change, now_s, self.last_switch_t)
        idx = self.active_member.unsqueeze(0)
        self.member_ticks.scatter_add_(1, idx.T, torch.ones_like(idx.T))
        return (torch.stack(skills).gather(0, idx).squeeze(0),
                torch.stack(terms).gather(0, idx).squeeze(0))


def _merge_decisions(chosen, switch, rule_chosen, rule_switch, decisions, macro_tick):
    """Keep the 150 ms rule controller independent of any 300 ms network in the batch."""
    chosen.copy_(rule_chosen)
    switch.copy_(rule_switch)
    for slots, skill, terminate in decisions:
        chosen[slots] = skill
        switch[slots] = terminate if macro_tick else 0


class MatchRunner:
    """Reusable GPU parallel tournament engine for W simultaneous matches."""

    def __init__(
        self,
        nworld: int,
        *,
        lidar_opponent: bool = True,
        shared_localization: bool = False,
        dr_config: DomainRandomizationConfig | None = None,
        device: str = "cuda:0",
    ):
        self.n = int(nworld)
        self.device = device
        self.dev = wp.get_device(device)
        self.arena = ArenaV2(self.n, lidar_opponent=lidar_opponent, shared_localization=shared_localization,
                             dr_config=dr_config, device=device)
        self.legacy = LegacyAgentPool(self.n, device=device)
        self.belief = BeliefStateGPU(self.n, device=device)
        self.opp_model = OpponentModelGPU(self.n, device=device)
        self.skills = SkillLibraryGPU(self.n, device=device)
        self.switcher = HysteresisSwitcherGPU(self.n, device=device)
        self.obs_gpu = wp.zeros((self.n, 2, OBS_DIM), dtype=float, device=self.dev)
        self.mask_gpu = wp.zeros((self.n, 2, N_SKILLS), dtype=float, device=self.dev)
        self._chosen_buf = wp.full((self.n, 2), -1, dtype=int, device=self.dev)
        self._switch_buf = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self._v2_mask_buf = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self._nn_cache = {}
        self._bpr_cache = {}

    def _get_nn(self, ckpt_path: str):
        if ckpt_path not in self._nn_cache:
            pol, _ = load_checkpoint(Path(ckpt_path), device=self.device)
            self._nn_cache[ckpt_path] = pol
        return self._nn_cache[ckpt_path]

    def _get_bpr(self, bundle_path: str):
        if bundle_path not in self._bpr_cache:
            self._bpr_cache[bundle_path] = _BPRPortfolioGPU(bundle_path, device=self.device)
        return self._bpr_cache[bundle_path]

    @torch.no_grad()
    def _run_period(self, seeds, pairs, **kwargs):
        if len(pairs) != self.n:
            raise ValueError(f"Expected {self.n} agent pairs, got {len(pairs)}")
        # Torch and Warp share buffers. Order both frameworks on the same CUDA stream.
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(self.dev))):
            return self._play_period(seeds, pairs, **kwargs)

    def _play_period(
        self,
        seeds,
        pairs,
        *,
        golden: bool,
        lidar_opponent: bool | list[tuple[bool, bool]] | None = None,
        dr_config: DomainRandomizationConfig | None = None,
        use_default_dr: bool = True,
        dr_seed: int = 0,
        deterministic_nn: bool = True,
        record_trace: bool = False,
        diagnostics: bool = False,
    ):
        self.arena.reset(
            seeds,
            golden=golden,
            lidar_opponent=lidar_opponent,
            dr_config=dr_config,
            use_default_dr=use_default_dr,
            dr_seed=dr_seed,
        )
        self.belief.reset()
        self.opp_model.reset()
        self.skills.reset()

        leg_assign = []
        sw_assign = []
        v2_mask = np.zeros((self.n, 2), dtype=np.int32)
        nn_slots = {}   # ckpt_path -> list of (w, side)
        bpr_slots = {}  # bundle_path -> list of (w, side)

        for w, (r_name, w_name) in enumerate(pairs):
            la = [None, None]
            sa = [None, None]
            for side, name in enumerate((r_name, w_name)):
                if name.startswith("legacy_"):
                    la[side] = name
                elif name in V2_MODE_ID:
                    sa[side] = name
                    v2_mask[w, side] = 1
                elif name.startswith("nn:"):
                    ckpt = name[3:]
                    nn_slots.setdefault(ckpt, []).append((w, side))
                    v2_mask[w, side] = 1
                elif name.startswith("bpr:"):
                    bpath = name[4:]
                    bpr_slots.setdefault(bpath, []).append((w, side))
                    sa[side] = "v2_hysteresis"  # provides heuristic fallback if portfolio uses it
                    v2_mask[w, side] = 1
                else:
                    raise ValueError(f"Unknown agent spec: {name}")
            leg_assign.append(tuple(la))
            sw_assign.append(tuple(sa))

        self.legacy.configure(leg_assign)
        self.switcher.configure(sw_assign)
        self._v2_mask_buf.assign(v2_mask)
        has_v2 = bool(v2_mask.any())
        has_nn = bool(nn_slots)
        has_bpr = bool(bpr_slots)

        nn_hidden = {
            ckpt: self._get_nn(ckpt).init_hidden(len(slots), device=self.device)
            for ckpt, slots in nn_slots.items()
        }
        for bpath, slots in bpr_slots.items():
            self._get_bpr(bpath).reset(len(slots))

        trace = [] if record_trace else None
        obs_t_all = wp.to_torch(self.obs_gpu)
        mask_t_all = wp.to_torch(self.mask_gpu)

        def indices(group):
            return {key: tuple(torch.tensor(slots, device=self.device, dtype=torch.long).T.unbind())
                    for key, slots in group.items()}

        nn_indices, bpr_indices = indices(nn_slots), indices(bpr_slots)
        chosen = wp.to_torch(self._chosen_buf)
        switch = wp.to_torch(self._switch_buf)
        rule_chosen = wp.to_torch(self.switcher.chosen_skill)
        rule_switch = wp.to_torch(self.switcher.do_switch)
        posteriors = wp.to_torch(self.opp_model.posterior)
        alerts = wp.to_torch(self.opp_model.kinematics)[:, :, 7]
        decisions = []
        if diagnostics and not golden:
            live = wp.to_torch(self.arena.live_score)
            scores = live.new_empty((self.arena.max_control_steps, self.n, 2))
        for step in range(self.arena.max_control_steps):
            cars_v2, dets, _, _ = self.arena.observe()
            self.arena.cmd.zero_()
            self.legacy.step(self.arena, golden=golden)

            if has_v2:
                tracks, summary = self.belief.update(cars_v2, dets, self.arena.ticks, self.arena.active)
                post, kin = self.opp_model.update(cars_v2, summary, self.arena.active)
                self.skills.evaluate(cars_v2, tracks, summary, kin, self.arena.ticks, self.arena.active, golden=golden)
                sw_chosen, sw_do = self.switcher.select(self.arena.active, self.arena.ticks, golden, summary, post, self.skills)

                if has_nn or has_bpr:
                    macro_tick = step % 2 == 0
                    if macro_tick:
                        build_obs_gpu(cars_v2, summary, post, kin, self.skills, self.arena.ticks,
                                      golden, self.obs_gpu, self.mask_gpu)
                        decisions.clear()
                        for ckpt, slots in nn_indices.items():
                            sk, tm, _, _, _, nn_hidden[ckpt] = self._get_nn(ckpt).act(
                                obs_t_all[slots], mask_t_all[slots], nn_hidden[ckpt],
                                deterministic=deterministic_nn,
                            )
                            decisions.append((slots, sk.int(), tm.int()))
                        for bundle, slots in bpr_indices.items():
                            sk, tm = self._get_bpr(bundle).act_batch(
                                obs_t_all[slots], mask_t_all[slots], posteriors[slots],
                                alerts[slots], step * 0.15, rule_chosen[slots], rule_switch[slots],
                            )
                            decisions.append((slots, sk.int(), tm.int()))
                    _merge_decisions(chosen, switch, rule_chosen, rule_switch, decisions, macro_tick)
                    self.skills.execute(
                        cars_v2, kin, self.arena.ticks, self.arena.active,
                        self._v2_mask_buf, self._chosen_buf, self._switch_buf, self.arena.cmd,
                    )
                else:
                    self.skills.execute(
                        cars_v2, kin, self.arena.ticks, self.arena.active,
                        self._v2_mask_buf, sw_chosen, sw_do, self.arena.cmd,
                    )

            if record_trace and step % 2 == 0:
                q_np = self.arena.data.qpos.numpy()[0].copy()
                b_tr = self.belief.tracks.numpy()[0].copy() if has_v2 else None
                b_sum = self.belief.summary.numpy()[0].copy() if has_v2 else None
                o_post = self.opp_model.posterior.numpy()[0].copy() if has_v2 else None
                ex_sk = self.skills.exec_skill.numpy()[0].copy() if has_v2 else None
                trace.append(dict(
                    t=round(step * 0.15, 2),
                    q=q_np,
                    belief_tracks=b_tr,
                    belief_summary=b_sum,
                    opp_post=o_post,
                    exec_skill=ex_sk,
                    live_score=self.arena.live_score.numpy()[0].copy(),
                ))

            self.arena.step()
            if diagnostics and not golden:
                scores[step].copy_(live)

        res = self.arena.finish()
        out = {
            "score": res["score"].numpy().copy(),
            "winner": res["winner"].numpy().copy(),
            "valid": res["valid"].numpy().copy(),
            "health": res["health"].numpy().copy(),
            "foul_counts": res["foul_counts"].numpy().copy(),
            "gold_time": res["gold_time"].numpy().copy(),
            "switches": self.skills.switch_counts.numpy().copy(),
            "skill_usage": self.skills.skill_usage.numpy().copy(),
            "disc_colors": res["disc_colors"].numpy().copy(),
            "disc_values": res["disc_values"].numpy().copy(),
        }
        if record_trace:
            out["trace"] = trace
        if diagnostics and not golden:
            out["peak"] = scores.amax(0).cpu().numpy()
            out["peak_final_15s"] = scores[-100:].amax(0).cpu().numpy()
            out["at_horn"] = scores[-1].cpu().numpy()
        if bpr_slots and not golden:
            out["portfolio"] = {}
            for path, slots in bpr_slots.items():
                bpr = self._get_bpr(path)
                out["portfolio"][path] = dict(
                    slots=slots, names=bpr.spec["portfolio_names"],
                    member_ticks=bpr.member_ticks.cpu().tolist(),
                    member_changes=bpr.member_changes.cpu().tolist(),
                    exploit_ticks=bpr.exploit_ticks.cpu().tolist(),
                )
        return out

    def play_matches(
        self,
        seeds,
        pairs,
        *,
        play_golden_on_tie: bool = True,
        gold_seed_offset: int = 800000,
        lidar_opponent: bool | list[tuple[bool, bool]] | None = None,
        dr_config: DomainRandomizationConfig | None = None,
        use_default_dr: bool = True,
        dr_seed: int = 0,
        deterministic_nn: bool = True,
        record_trace: bool = False,
        diagnostics: bool = False,
    ):
        """Play full regulation + (optional) Golden Goal tiebreaker on GPU."""
        reg = self._run_period(
            seeds, pairs, golden=False, lidar_opponent=lidar_opponent,
            dr_config=dr_config, use_default_dr=use_default_dr, dr_seed=dr_seed,
            deterministic_nn=deterministic_nn, record_trace=record_trace, diagnostics=diagnostics,
        )
        valid = torch.as_tensor(reg["valid"], device=self.device).bool()
        winner = torch.as_tensor(reg["winner"], device=self.device)
        need_gold = valid & (winner < 0) & play_golden_on_tie
        gold_winner = torch.full_like(winner, -1)
        gold_time = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        gold_health = torch.zeros_like(winner)
        if need_gold.any().item() or (diagnostics and play_golden_on_tie):
            g_seeds = [int(s) + gold_seed_offset for s in seeds]
            gold = self._run_period(
                g_seeds, pairs, golden=True, lidar_opponent=lidar_opponent,
                dr_config=dr_config, use_default_dr=use_default_dr, dr_seed=dr_seed + 10007,
                deterministic_nn=deterministic_nn, record_trace=False,
            )
            if diagnostics:
                # Same independent reset for every layout. Unneeded gold games
                # are diagnostic only and never change the official outcome.
                reg["gold_probe_winner"] = gold["winner"]
                reg["gold_probe_valid"] = gold["valid"]
                reg["gold_probe_time"] = gold["gold_time"]
            def used(field, default):
                return torch.where(need_gold, torch.as_tensor(gold[field], device=self.device), default)

            gold_winner = used("winner", gold_winner)
            gold_time = used("gold_time", gold_time)
            gold_health = used("health", gold_health)
            valid = valid & (~need_gold | torch.as_tensor(gold["valid"], device=self.device).bool())
            winner = torch.where(need_gold, gold_winner, winner).masked_fill(~valid, -1)

        reg["final_winner"] = winner.cpu().numpy()
        reg["final_valid"] = valid.int().cpu().numpy()
        reg["did_gold"] = need_gold.int().cpu().numpy()
        reg["gold_winner"] = gold_winner.cpu().numpy()
        reg["gold_time_tiebreak"] = gold_time.cpu().numpy()
        reg["gold_health"] = gold_health.cpu().numpy()
        return reg
