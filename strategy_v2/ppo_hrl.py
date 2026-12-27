"""GPU-parallel zero-copy Recurrent GRU-PPO + Option-Critic Hierarchical RL Trainer.

Grounded in:
  - CleanRL Recurrent PPO (Huang et al., JMLR 2022)
  - Option-Critic with deliberation/opportunity-cost switching (Harb et al., AAAI 2018)
  - DeepMind 1v1 Robot Soccer self-play & Domain Randomization (Haarnoja et al., Science Robotics 2024)

Runs MuJoCo Warp physics + persistent belief + 12-skill geometry + PyTorch CUDA
GRU-PPO updates completely on GPU with atomic per-checkpoint saving and resume.
"""
import argparse
from copy import deepcopy
from functools import wraps
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from strategy_v2.arena_v2 import ArenaV2, DomainRandomizationConfig
from strategy_v2.belief import BeliefStateGPU
from strategy_v2.hysteresis_switcher import HysteresisSwitcherGPU, V2_MODE_ID
from strategy_v2.legacy_adapter import LegacyAgentPool
from strategy_v2.obs_builder import OBS_DIM, build_obs_gpu
from strategy_v2.opponent_model import OpponentModelGPU
from strategy_v2.policy_net import GRUHRLPolicy, checkpoint_payload, export_onnx, load_checkpoint, save_payload
from strategy_v2.skills import N_SKILLS, SkillLibraryGPU, WAYPOINTS


DEFAULT_TRAIN_OPPONENTS = (
    ("legacy_switch_gate_race", 0.14),
    ("legacy_learned_gate", 0.12),
    ("legacy_raid", 0.12),
    ("legacy_poach", 0.10),
    ("legacy_intercept", 0.06),
    ("legacy_sweep", 0.04),
    ("v2_hysteresis", 0.14),
    ("v2_exile_raider", 0.10),
    ("v2_stage_buzzer", 0.08),
    ("v2_combo_scorer", 0.05),
    ("v2_tempo_disruptor", 0.05),
)


def _shared_rollout_stream(method):
    """Serialize zero-copy policy reads/writes with the Warp physics graph."""
    @wraps(method)
    def run(self, *args, **kwargs):
        with wp.ScopedStream(wp.stream_from_torch(self.device), sync_exit=True):
            return method(self, *args, **kwargs)
    return run


def _terminal_rewards(rewards, active, valid, winners, scores, sides, golden):
    """Discard failed worlds entirely and score the last live step on CUDA."""
    valid = valid.bool() & active.bool().any(dim=0)
    active[:, ~valid] = 0
    rewards.masked_fill_(active == 0, 0.0)
    worlds = torch.arange(sides.numel(), device=sides.device)
    last = (active.sum(dim=0).long() - 1).clamp_min(0)
    wins = valid & (winners == sides)
    losses = valid & (winners == 1 - sides)
    terminal = 12.0 * (wins.float() - losses.float())
    if not golden:
        margin = scores[worlds, sides] - scores[worlds, 1 - sides]
        terminal += 0.15 * margin.clamp(-15, 15).float()
    rewards[last, worlds] += terminal.masked_fill(~valid, 0.0)
    return valid, wins, losses


def _time_chunks(sequence, length):
    """Return [length, chunk*world, ...], with zero training weights in the tail."""
    pad = (-sequence.shape[0]) % length
    if pad:
        sequence = torch.cat((sequence, sequence.new_zeros((pad, *sequence.shape[1:]))))
    return sequence.unflatten(0, (-1, length)).transpose(0, 1).flatten(1, 2)


@wp.kernel(enable_backward=False)
def _enemy_buried_value(
    q: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=int),
    values: wp.array2d(dtype=int),
    learn_side: wp.array(dtype=int),
    buried_out: wp.array(dtype=float),
):
    w = wp.tid()
    s = learn_side[w]
    opp_color = 2 - s  # side 0 (red) -> opp is white (2); side 1 (white) -> opp is red (1)
    tot = float(0.0)
    for i in range(32):
        if colors[w, i] == opp_color and values[w, i] >= 3:
            y = q[w, 4 + 3 * i + 1] * 1000.0
            if wp.min(y, 2000.0 - y) < 95.0:
                tot += float(values[w, i])
    buried_out[w] = tot


class PPORunner:
    """Self-contained GPU PPO trainer usable both standalone (Stage 3) and as a PSRO BR Oracle (Stage 4)."""

    def __init__(
        self,
        nworld: int = 48,
        *,
        lidar_opponent: bool = True,
        lr: float = 3e-4,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        chunk_len: int = 40,
        minibatch_chunks: int = 32,
        device: str = "cuda:0",
    ):
        self.n = int(nworld)
        self.device = device
        self.dev = wp.get_device(device)
        self.lidar_opponent = bool(lidar_opponent)
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.chunk_len = chunk_len
        self.minibatch_chunks = minibatch_chunks
        if min(ppo_epochs, chunk_len, minibatch_chunks) <= 0:
            raise ValueError("Epochs, chunk length and minibatch size must be positive")

        self.arena = ArenaV2(self.n, lidar_opponent=self.lidar_opponent, device=device)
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
        self._learn_side_wp = wp.zeros(self.n, dtype=int, device=self.dev)
        self._buried_wp = wp.zeros(self.n, dtype=float, device=self.dev)
        self._opp_nn_cache = {}

    def _get_opp_nn(self, ckpt_path: str):
        if ckpt_path not in self._opp_nn_cache:
            pol, _ = load_checkpoint(Path(ckpt_path), device=self.device)
            self._opp_nn_cache[ckpt_path] = pol
        return self._opp_nn_cache[ckpt_path]

    @_shared_rollout_stream
    def _collect_episode_batch(
        self,
        policy: GRUHRLPolicy,
        seeds: list[int],
        opponent_mixture: list[tuple[str, float]],
        *,
        golden: bool,
        dr_config: DomainRandomizationConfig | None,
        dr_seed: int,
        rng: np.random.Generator,
        self_play_policy: GRUHRLPolicy | None = None,
    ):
        W = self.n
        names = [x[0] for x in opponent_mixture]
        probs = np.asarray([x[1] for x in opponent_mixture], dtype=np.float64)
        probs = probs / probs.sum()
        sampled_opps = rng.choice(names, size=W, p=probs).tolist()

        # Half Red (0), half White (1) every batch for perfect color symmetry.
        learn_sides = np.array([w % 2 for w in range(W)], dtype=np.int32)
        rng.shuffle(learn_sides)
        self._learn_side_wp.assign(learn_sides)

        self.arena.reset(
            seeds,
            golden=golden,
            lidar_opponent=self.lidar_opponent,
            dr_config=dr_config,
            use_default_dr=False,
            dr_seed=dr_seed,
        )
        self.belief.reset()
        self.opp_model.reset()
        self.skills.reset()

        leg_assign = []
        sw_assign = []
        v2_mask = np.zeros((W, 2), dtype=np.int32)
        opp_nn_slots = {}
        selfplay_slots = []

        for w in range(W):
            ls = int(learn_sides[w])
            os = 1 - ls
            v2_mask[w, ls] = 1
            la = [None, None]
            sa = [None, None]
            oname = sampled_opps[w]
            if oname == "self_play" and self_play_policy is not None:
                selfplay_slots.append((w, os))
                v2_mask[w, os] = 1
            elif oname.startswith("legacy_"):
                la[os] = oname
            elif oname in V2_MODE_ID:
                sa[os] = oname
                v2_mask[w, os] = 1
            elif oname.startswith("nn:"):
                ckpt = oname[3:]
                opp_nn_slots.setdefault(ckpt, []).append((w, os))
                v2_mask[w, os] = 1
            else:
                raise ValueError(f"Unknown or unconfigured opponent: {oname}")
            leg_assign.append(tuple(la))
            sw_assign.append(tuple(sa))

        self.legacy.configure(leg_assign)
        self.switcher.configure(sw_assign)
        self._v2_mask_buf.assign(v2_mask)
        heuristic = wp.to_torch(self.switcher.side_mask).bool()

        T = self.arena.max_control_steps // 2  # macro step every 2 control ticks (0.30s)
        obs_buf = torch.zeros((T, W, OBS_DIM), dtype=torch.float32, device=self.device)
        mask_buf = torch.zeros((T, W, N_SKILLS), dtype=torch.float32, device=self.device)
        skill_buf = torch.zeros((T, W), dtype=torch.int64, device=self.device)
        term_buf = torch.zeros((T, W), dtype=torch.int64, device=self.device)
        term_elig_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        logp_s_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        logp_t_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        val_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        rew_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        active_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        done_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
        done_buf[0].fill_(1.0)

        h_learn = policy.init_hidden(W, device=self.device)
        h_self = self_play_policy.init_hidden(len(selfplay_slots), device=self.device) if selfplay_slots else None
        h_opp_nn = {
            ckpt: self._get_opp_nn(ckpt).init_hidden(len(slots), device=self.device)
            for ckpt, slots in opp_nn_slots.items()
        }

        w_idx_t = torch.arange(W, device=self.device, dtype=torch.long)
        s_idx_t = torch.as_tensor(learn_sides, device=self.device, dtype=torch.long)
        o_idx_t = 1 - s_idx_t
        def indices(slots):
            return torch.as_tensor(slots, device=self.device, dtype=torch.long).unbind(1)

        if selfplay_slots:
            selfplay_indices = indices(selfplay_slots)
        nn_indices = {ckpt: indices(slots) for ckpt, slots in opp_nn_slots.items()}

        obs_t_all = wp.to_torch(self.obs_gpu)
        mask_t_all = wp.to_torch(self.mask_gpu)
        live_sc_t = wp.to_torch(self.arena.live_score)
        foul_pen_t = wp.to_torch(self.arena.step_foul_penalty)
        active_t = wp.to_torch(self.arena.active)
        ticks_t = wp.to_torch(self.arena.ticks)
        summary_t = wp.to_torch(self.belief.summary)
        exec_skill_t = wp.to_torch(self.skills.exec_skill)
        exec_phase_t = wp.to_torch(self.skills.exec_phase)
        exec_meta_t = wp.to_torch(self.skills.exec_meta)
        skill_usage = wp.to_torch(self.skills.skill_usage)
        skill_elig_buf = torch.zeros_like(term_elig_buf)
        chosen_t = wp.to_torch(self._chosen_buf)
        switch_t = wp.to_torch(self._switch_buf)
        sw_chosen_t = wp.to_torch(self.switcher.chosen_skill)
        sw_do_t = wp.to_torch(self.switcher.do_switch)
        buried_t = wp.to_torch(self._buried_wp)

        prev_true_margin = torch.zeros(W, dtype=torch.float32, device=self.device)
        prev_voi = torch.zeros(W, dtype=torch.float32, device=self.device)
        prev_buried = torch.zeros(W, dtype=torch.float32, device=self.device)

        policy.eval()
        with torch.no_grad():
            for m_step in range(T):
                # --- Tick 0 of macro step (neural decision point) ---
                cars_v2, dets, _, _ = self.arena.observe()
                self.arena.cmd.zero_()
                self.legacy.step(self.arena, golden=golden)

                tracks, summary = self.belief.update(cars_v2, dets, self.arena.ticks, self.arena.active)
                post, kin = self.opp_model.update(cars_v2, summary, self.arena.active)
                self.skills.evaluate(cars_v2, tracks, summary, kin, self.arena.ticks, self.arena.active, golden=golden)
                self.switcher.select(self.arena.active, self.arena.ticks, golden, summary, post, self.skills)
                build_obs_gpu(cars_v2, summary, post, kin, self.skills, self.arena.ticks, golden, self.obs_gpu, self.mask_gpu)

                obs_l = obs_t_all[w_idx_t, s_idx_t]
                mask_l = mask_t_all[w_idx_t, s_idx_t]
                sk_l, tm_l, lp_s, lp_t, val_l, h_learn = policy.act(obs_l, mask_l, h_learn, deterministic=False)

                cur_sk_l = exec_skill_t[w_idx_t, s_idx_t]
                cur_ph_l = exec_phase_t[w_idx_t, s_idx_t]
                in_push_l = exec_meta_t[w_idx_t, s_idx_t, 5]
                now = ticks_t.float() * 0.005
                route_running = ((cur_sk_l >= 0) & (cur_ph_l < WAYPOINTS)
                                 & (now < exec_meta_t[w_idx_t, s_idx_t, 1])).float()
                usage_before = skill_usage[w_idx_t, s_idx_t, sk_l]

                obs_buf[m_step] = obs_l
                mask_buf[m_step] = mask_l
                skill_buf[m_step] = sk_l
                term_buf[m_step] = tm_l
                term_elig_buf[m_step] = route_running
                logp_s_buf[m_step] = lp_s
                logp_t_buf[m_step] = lp_t
                val_buf[m_step] = val_l
                active_buf[m_step] = active_t.to(torch.float32)

                # Copy heuristic switcher defaults into buffer, then override neural slots on GPU!
                chosen_t.copy_(sw_chosen_t)
                switch_t.copy_(sw_do_t)
                chosen_t[w_idx_t, s_idx_t] = sk_l.to(torch.int32)
                switch_t[w_idx_t, s_idx_t] = tm_l.to(torch.int32)

                if selfplay_slots and self_play_policy is not None:
                    ws, ss = selfplay_indices
                    sk_sp, tm_sp, _, _, _, h_self = self_play_policy.act(obs_t_all[ws, ss], mask_t_all[ws, ss], h_self, deterministic=False)
                    chosen_t[ws, ss] = sk_sp.to(torch.int32)
                    switch_t[ws, ss] = tm_sp.to(torch.int32)

                for ckpt, (ws, ss) in nn_indices.items():
                    pol_o = self._get_opp_nn(ckpt)
                    sk_o, tm_o, _, _, _, h_opp_nn[ckpt] = pol_o.act(obs_t_all[ws, ss], mask_t_all[ws, ss], h_opp_nn[ckpt], deterministic=True)
                    chosen_t[ws, ss] = sk_o.to(torch.int32)
                    switch_t[ws, ss] = tm_o.to(torch.int32)

                self.skills.execute(
                    cars_v2, kin, self.arena.ticks, self.arena.active,
                    self._v2_mask_buf, self._chosen_buf, self._switch_buf, self.arena.cmd,
                )
                self.arena.step()
                foul_step = foul_pen_t[w_idx_t, s_idx_t].clone()

                # --- Tick 1 of macro step (follow committed route without mid-switch) ---
                cars_v2, dets, _, _ = self.arena.observe()
                self.arena.cmd.zero_()
                self.legacy.step(self.arena, golden=golden)
                tracks, summary = self.belief.update(cars_v2, dets, self.arena.ticks, self.arena.active)
                post, kin = self.opp_model.update(cars_v2, summary, self.arena.active)
                self.skills.evaluate(cars_v2, tracks, summary, kin, self.arena.ticks, self.arena.active, golden=golden)
                self.switcher.select(self.arena.active, self.arena.ticks, golden, summary, post, self.skills)
                # A neural opponent can finish a route between macro ticks too.
                # Keep its most recent proposal available for that auto-commit.
                torch.where(heuristic, sw_chosen_t, chosen_t, out=chosen_t)
                torch.mul(sw_do_t, heuristic, out=switch_t)
                self.skills.execute(
                    cars_v2, kin, self.arena.ticks, self.arena.active,
                    self._v2_mask_buf, self._chosen_buf, self._switch_buf, self.arena.cmd,
                )
                self.arena.step()
                foul_step = foul_step + foul_pen_t[w_idx_t, s_idx_t]
                skill_elig_buf[m_step] = skill_usage[w_idx_t, s_idx_t, sk_l] > usage_before

                # Dense intermediate shaping rewards (masked by active_buf[m_step]).
                cur_margin = (live_sc_t[w_idx_t, s_idx_t] - live_sc_t[w_idx_t, o_idx_t]).to(torch.float32)
                d_margin = cur_margin - prev_true_margin
                prev_true_margin = cur_margin

                cur_voi = summary_t[w_idx_t, s_idx_t, 10:16].sum(dim=-1)
                voi_drop = torch.clamp(prev_voi - cur_voi, min=0.0) if m_step > 0 else torch.zeros_like(cur_voi)
                prev_voi = cur_voi

                wp.launch(
                    _enemy_buried_value,
                    W,
                    [self.arena.data.qpos, self.arena._colors, self.arena._values, self._learn_side_wp, self._buried_wp],
                    device=self.dev,
                )
                buried_gain = torch.clamp(buried_t - prev_buried, min=0.0) if m_step > 0 else torch.zeros_like(buried_t)
                prev_buried = buried_t.clone()

                sw_cost = route_running * tm_l.to(torch.float32) * torch.where(in_push_l > 0.5, 0.05, 0.015)
                step_r = (0.20 * d_margin + 0.035 * buried_gain + 0.02 * voi_drop - sw_cost - foul_step) * active_buf[m_step]
                rew_buf[m_step] = step_r

        res = self.arena.finish()
        valid, won, lost = _terminal_rewards(
            rew_buf, active_buf, wp.to_torch(res["valid"]), wp.to_torch(res["winner"]),
            wp.to_torch(res["score"]), s_idx_t, golden,
        )
        valid_cnt, wins, losses = torch.stack([valid.sum(), won.sum(), lost.sum()]).tolist()
        if valid_cnt == 0:
            raise RuntimeError("No valid trajectories in this update; refusing to train or select a checkpoint")
        ties = valid_cnt - wins - losses
        fouls = wp.to_torch(res["foul_counts"])[w_idx_t, s_idx_t]
        switches = wp.to_torch(self.skills.switch_counts)[w_idx_t, s_idx_t]

        # Compute exact masked GAE over the full episode.
        adv_buf = torch.zeros_like(rew_buf)
        ret_buf = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(W, dtype=torch.float32, device=self.device)
        next_val = torch.zeros(W, dtype=torch.float32, device=self.device)
        for t in reversed(range(T)):
            act_m = active_buf[t]
            next_m = active_buf[t + 1] if (t + 1 < T) else torch.zeros(W, dtype=torch.float32, device=self.device)
            delta = rew_buf[t] + self.gamma * next_val * next_m - val_buf[t]
            last_gae = (delta + self.gamma * self.gae_lambda * next_m * last_gae) * act_m
            adv_buf[t] = last_gae
            ret_buf[t] = last_gae + val_buf[t]
            next_val = val_buf[t]

        metrics = {
            "golden": int(golden),
            "valid": valid_cnt,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": wins / max(1, valid_cnt),
            "points_rate": (wins + 0.5 * ties) / max(1, valid_cnt),
            "mean_return": float(rew_buf.sum().item() / valid_cnt),
            "foul_events": int(fouls[valid].sum().item()),
            "switches_per_game": float(switches[valid].float().mean().item()),
        }
        batch = {
            "obs": obs_buf,
            "mask": mask_buf,
            "skill": skill_buf,
            "term": term_buf,
            "term_elig": term_elig_buf,
            "skill_elig": skill_elig_buf,
            "logp_s": logp_s_buf,
            "logp_t": logp_t_buf,
            "adv": adv_buf,
            "ret": ret_buf,
            "active": active_buf,
            "done": done_buf,
        }
        if valid_cnt < W:
            # Remove failed worlds before the GRU. A zero loss weight alone
            # cannot suppress a nonfinite observation or return.
            batch = {key: values[:, valid] for key, values in batch.items()}
        return batch, metrics

    def _ppo_update(self, policy: GRUHRLPolicy, optimizer: torch.optim.Optimizer, batch: dict):
        policy.train()
        T, W, _ = batch["obs"].shape
        L = self.chunk_len

        # Precompute hidden states at each chunk start under current policy for accurate truncated BPTT.
        with torch.no_grad():
            h = policy.init_hidden(W, device=self.device)
            chunk_h0 = []
            for t in range(T):
                if t % L == 0:
                    chunk_h0.append(h.clone())
                h = h * (1.0 - batch["done"][t].unsqueeze(-1))
                _, _, _, h = policy.forward_step(batch["obs"][t], h)
            h0_chunks = torch.stack(chunk_h0, dim=0)  # [C, W, H] -> reshape [C*W, H]

        def to_chunks(x):
            return _time_chunks(x, L)

        obs_c = to_chunks(batch["obs"])
        mask_c = to_chunks(batch["mask"])
        skill_c = to_chunks(batch["skill"])
        term_c = to_chunks(batch["term"])
        telig_c = to_chunks(batch["term_elig"])
        selig_c = to_chunks(batch["skill_elig"])
        old_lps_c = to_chunks(batch["logp_s"])
        old_lpt_c = to_chunks(batch["logp_t"])
        adv_c = to_chunks(batch["adv"])
        ret_c = to_chunks(batch["ret"])
        act_c = to_chunks(batch["active"])
        done_c = to_chunks(batch["done"])
        h0_c = h0_chunks.flatten(0, 1)

        # Normalize advantages over active steps only.
        valid_mask = act_c > 0.5
        if valid_mask.sum() < 4:
            return {"pg_loss": 0.0, "v_loss": 0.0, "ent": 0.0}
        adv_mean = adv_c[valid_mask].mean()
        adv_std = adv_c[valid_mask].std().clamp(min=1e-6)
        adv_norm = (adv_c - adv_mean) / adv_std

        live_chunks = torch.where(valid_mask.any(dim=0))[0]
        total_chunks = len(live_chunks)
        mb = min(self.minibatch_chunks, total_chunks)
        pg_losses, v_losses, ents = [], [], []

        for _ in range(self.ppo_epochs):
            perm = live_chunks[torch.randperm(total_chunks, device=self.device)]
            for start in range(0, total_chunks, mb):
                idx = perm[start:start + mb]
                new_lps, new_lpt, ent_s, ent_t, new_v = policy.evaluate_sequence(
                    obs_c[:, idx], mask_c[:, idx], h0_c[idx], skill_c[:, idx], term_c[:, idx], done_c[:, idx]
                )
                act_m = act_c[:, idx]
                telig = telig_c[:, idx] * act_m
                selig = selig_c[:, idx] * act_m
                denom = act_m.sum().clamp(min=1.0)

                # A proposed skill does not affect a route that simply continued
                # through both ticks. Only the termination action was executed.
                new_lp = selig * new_lps + telig * new_lpt
                old_lp = selig * old_lps_c[:, idx] + telig * old_lpt_c[:, idx]
                log_ratio = torch.clamp(new_lp - old_lp, -10.0, 10.0)
                ratio = torch.exp(log_ratio)

                adv_mb = adv_norm[:, idx]
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = (torch.max(pg1, pg2) * act_m).sum() / denom

                v_loss = 0.5 * (((new_v - ret_c[:, idx]) ** 2) * act_m).sum() / denom
                ent = (selig * ent_s + 0.35 * telig * ent_t).sum() / denom
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ents.append(float(ent.item()))

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "ent": float(np.mean(ents)),
        }

    @_shared_rollout_stream
    def bc_pretrain(
        self,
        policy: GRUHRLPolicy,
        *,
        batches: int = 2,
        seed_base: int = 5050000,
        lr: float = 1.5e-3,
        epochs: int = 14,
    ):
        """Warm-start GRU-PPO by jointly cloning Regulation + Golden Goal Stage 1 v2_hysteresis trajectories."""
        if batches <= 0:
            return
        W = self.n
        L = self.chunk_len
        rng = np.random.default_rng(seed_base)
        opt = torch.optim.Adam(policy.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss(reduction="none")
        bce = nn.BCEWithLogitsLoss(reduction="none")
        w_idx_t = torch.arange(W, device=self.device, dtype=torch.long)

        all_obs, all_mask, all_sk, all_sw, all_wt = [], [], [], [], []
        for b in range(batches):
            golden = (b % 2 == 1)
            seeds = [seed_base + b * 1000 + w for w in range(W)]
            mix_names = [x[0] for x in DEFAULT_TRAIN_OPPONENTS]
            mix_p = np.asarray([x[1] for x in DEFAULT_TRAIN_OPPONENTS], dtype=np.float64)
            mix_p /= mix_p.sum()
            opps = rng.choice(mix_names, size=W, p=mix_p).tolist()
            learn_sides = np.array([w % 2 for w in range(W)], dtype=np.int32)
            s_idx_t = torch.as_tensor(learn_sides, device=self.device, dtype=torch.long)

            self.arena.reset(seeds, golden=golden, lidar_opponent=self.lidar_opponent, use_default_dr=False)
            self.belief.reset()
            self.opp_model.reset()
            self.skills.reset()
            leg_a, sw_a = [], []
            v2_mask = np.zeros((W, 2), dtype=np.int32)
            for w in range(W):
                ls = int(learn_sides[w])
                os = 1 - ls
                la, sa = [None, None], [None, None]
                sa[ls] = "v2_hysteresis"
                v2_mask[w, ls] = 1
                if opps[w].startswith("legacy_"):
                    la[os] = opps[w]
                else:
                    sa[os] = opps[w]
                    v2_mask[w, os] = 1
                leg_a.append(tuple(la))
                sw_a.append(tuple(sa))
            self.legacy.configure(leg_a)
            self.switcher.configure(sw_a)
            self._v2_mask_buf.assign(v2_mask)

            T = self.arena.max_control_steps // 2
            obs_buf = torch.zeros((T, W, OBS_DIM), dtype=torch.float32, device=self.device)
            mask_buf = torch.zeros((T, W, N_SKILLS), dtype=torch.float32, device=self.device)
            tgt_sk = torch.zeros((T, W), dtype=torch.int64, device=self.device)
            tgt_sw = torch.zeros((T, W), dtype=torch.float32, device=self.device)
            elig_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)
            act_buf = torch.zeros((T, W), dtype=torch.float32, device=self.device)

            obs_t_all = wp.to_torch(self.obs_gpu)
            mask_t_all = wp.to_torch(self.mask_gpu)
            sw_ch_t = wp.to_torch(self.switcher.chosen_skill)
            sw_do_t = wp.to_torch(self.switcher.do_switch)
            active_t = wp.to_torch(self.arena.active)

            for m_step in range(T):
                for sub in range(2):
                    cars_v2, dets, _, _ = self.arena.observe()
                    self.arena.cmd.zero_()
                    self.legacy.step(self.arena, golden=golden)
                    tracks, summary = self.belief.update(cars_v2, dets, self.arena.ticks, self.arena.active)
                    post, kin = self.opp_model.update(cars_v2, summary, self.arena.active)
                    self.skills.evaluate(cars_v2, tracks, summary, kin, self.arena.ticks, self.arena.active, golden=golden)
                    sw_chosen, sw_do = self.switcher.select(self.arena.active, self.arena.ticks, golden, summary, post, self.skills)
                    if sub == 0:
                        build_obs_gpu(cars_v2, summary, post, kin, self.skills, self.arena.ticks, golden, self.obs_gpu, self.mask_gpu)
                        obs_buf[m_step] = obs_t_all[w_idx_t, s_idx_t]
                        mask_buf[m_step] = mask_t_all[w_idx_t, s_idx_t]
                        sk_lab = sw_ch_t[w_idx_t, s_idx_t].to(torch.int64)
                        valid_lab = (sk_lab >= 0) & (sk_lab < N_SKILLS)
                        tgt_sk[m_step] = torch.where(valid_lab, sk_lab, torch.full_like(sk_lab, 8))
                        tgt_sw[m_step] = (sw_do_t[w_idx_t, s_idx_t] > 0).to(torch.float32)
                        elig_buf[m_step] = valid_lab.to(torch.float32)
                        act_buf[m_step] = active_t.to(torch.float32)
                    self.skills.execute(cars_v2, kin, self.arena.ticks, self.arena.active, self._v2_mask_buf, sw_chosen, sw_do, self.arena.cmd)
                    self.arena.step()

            valid = wp.to_torch(self.arena.finish()["valid"]).bool()
            if not valid.any():
                raise RuntimeError("No valid demonstrations in this cloning batch")
            def chunks(tensor):
                return _time_chunks(tensor[:, valid], L)

            all_obs.append(chunks(obs_buf))
            all_mask.append(chunks(mask_buf))
            all_sk.append(chunks(tgt_sk))
            all_sw.append(chunks(tgt_sw))
            wt_b = chunks(act_buf * elig_buf)
            # Upweight Golden Goal chunks slightly so shorter sudden-death episodes get equal BC gradient!
            all_wt.append(wt_b * (2.5 if golden else 1.0))

        obs_c = torch.cat(all_obs, dim=1)
        mask_c = torch.cat(all_mask, dim=1)
        sk_c = torch.cat(all_sk, dim=1)
        sw_c = torch.cat(all_sw, dim=1)
        wt_c = torch.cat(all_wt, dim=1)
        live_chunks = torch.where((wt_c > 0).any(dim=0))[0]
        total_ch = len(live_chunks)
        if total_ch == 0:
            raise RuntimeError("Teacher supplied no eligible demonstrations")
        mb = min(64, total_ch)

        policy.train()
        last_loss = 0.0
        last_acc = 0.0
        for ep in range(epochs):
            perm = live_chunks[torch.randperm(total_ch, device=self.device)]
            ep_loss = 0.0
            ep_steps = 0
            corr_sum = 0.0
            wt_sum = 0.0
            for st in range(0, total_ch, mb):
                idx = perm[st:st + mb]
                h = policy.init_hidden(len(idx), device=self.device)
                tot_loss = torch.tensor(0.0, device=self.device)
                for t in range(L):
                    s_log, t_log, _, h = policy.forward_step(obs_c[t, idx], h)
                    s_log = s_log.masked_fill(mask_c[t, idx] < 0.5, -1.0e9)
                    w_t = wt_c[t, idx]
                    ls_step = ce(s_log, sk_c[t, idx]) + 0.35 * bce(t_log, sw_c[t, idx])
                    tot_loss = tot_loss + (ls_step * w_t).sum() / w_t.sum().clamp(min=1.0)
                    with torch.no_grad():
                        corr_sum += float(((s_log.argmax(dim=-1) == sk_c[t, idx]).to(torch.float32) * (w_t > 0.0)).sum().item())
                        wt_sum += float((w_t > 0.0).sum().item())
                loss = tot_loss / float(L)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                ep_steps += 1
            last_loss = ep_loss / max(1, ep_steps)
            last_acc = corr_sum / max(1.0, wt_sum)
        print(f"[BC Warm-Start] batches={batches} chunks={total_ch} epochs={epochs} loss={last_loss:.4f} top1_acc={last_acc:.3f}", flush=True)

    def train(
        self,
        out_dir: Path,
        *,
        updates: int = 32,
        opponent_mixture: list[tuple[str, float]] | None = None,
        init_checkpoint: Path | None = None,
        seed_base: int = 5100000,
        dr_start_frac: float = 0.45,
        golden_every: int = 5,
        save_every: int = 4,
        bc_batches: int = 2,
        resume: bool = True,
    ):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_last = out_dir / "policy_last.pt"
        ckpt_best = out_dir / "policy_best.pt"
        log_path = out_dir / "train_log.json"

        if updates <= 0 or save_every <= 0:
            raise ValueError("updates and save_every must be positive")
        mix = list(opponent_mixture) if opponent_mixture is not None else list(DEFAULT_TRAIN_OPPONENTS)
        protocol = dict(
            seed_base=seed_base, nworld=self.n, lidar_opponent=self.lidar_opponent,
            opponent_mixture=[(str(name), float(prob)) for name, prob in mix],
            golden_every=golden_every, dr_start_frac=dr_start_frac,
        )
        torch.manual_seed(seed_base)
        rng = np.random.default_rng(seed_base)
        policy = GRUHRLPolicy().to(self.device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=self.lr, eps=1e-5)
        start_upd = 0
        history = []
        best_pr = -1.0
        best_snapshot = None
        ema_pr = 0.5

        def publish_training_files():
            if best_snapshot is not None:
                save_payload(ckpt_best, best_snapshot)
            tmp = log_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(history, indent=2), encoding="utf8")
            tmp.replace(log_path)

        if resume and ckpt_last.is_file():
            payload = torch.load(ckpt_last, map_location=self.device, weights_only=True)
            meta = payload.get("metadata", {})
            if payload.get("protocol", protocol) != protocol:
                raise ValueError("Training configuration differs from the checkpoint; use --init in a new directory")
            if meta.get("lidar_opponent", self.lidar_opponent) != self.lidar_opponent:
                raise ValueError("Sensor configuration differs from the checkpoint; use --init in a new directory")
            policy.load_state_dict(payload["state_dict"])
            if "optimizer" in payload:
                optimizer.load_state_dict(payload["optimizer"])
            start_upd = int(meta.get("update", 0))
            if start_upd > updates:
                raise ValueError(f"Checkpoint already contains {start_upd} updates, requested {updates}")
            history = payload.get("history", [])
            if "history" not in payload and log_path.is_file():
                history = json.loads(log_path.read_text(encoding="utf8"))[:start_upd]
            ema_pr = float(meta.get("ema_points_rate", history[-1]["ema_points_rate"] if history else 0.5))
            best_snapshot = payload.get("best_snapshot")
            if "best_snapshot" not in payload and ckpt_best.is_file():
                best_snapshot = torch.load(ckpt_best, map_location=self.device, weights_only=True)
            if best_snapshot is not None:
                best_pr = float(best_snapshot["metadata"].get("best_points_rate", -1.0))
            if (start_upd == updates and "best_snapshot" not in payload
                    and ckpt_best.is_file() and ckpt_best.with_suffix(".onnx").is_file()):
                return ckpt_best, history
            if "numpy_rng" in payload:
                rng.bit_generator.state = payload["numpy_rng"]
                torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), self.device)
                torch.set_rng_state(payload["torch_rng"].cpu())
            else:
                # Legacy archives saved weights, but not sampling states.
                print("[PPO] Legacy checkpoint: resuming with a fresh random stream", flush=True)
                rng = np.random.default_rng(seed_base + start_upd * 97)
            print(f"[PPO] Resuming from update {start_upd}/{updates} (best_pr={best_pr:.3f})", flush=True)
        elif init_checkpoint is not None:
            loaded, _ = load_checkpoint(Path(init_checkpoint), device=self.device)
            policy.load_state_dict(loaded.state_dict())
            print(f"[PPO] Warm-started from {init_checkpoint}", flush=True)
        elif bc_batches > 0:
            bc_seed = seed_base - 50000 if seed_base >= 50000 else seed_base + 50000
            self.bc_pretrain(policy, batches=bc_batches, seed_base=bc_seed)

        dr_cfg = DomainRandomizationConfig()
        t0 = monotonic()

        for upd in range(start_upd + 1, updates + 1):
            # Linear LR annealing down to 25% of initial LR.
            frac = 1.0 - 0.75 * ((upd - 1) / max(1, updates))
            for pg in optimizer.param_groups:
                pg["lr"] = self.lr * frac

            use_golden = (golden_every > 0) and (upd % golden_every == 0)
            use_dr = (upd / max(1, updates)) >= dr_start_frac
            seeds = [seed_base + upd * 1000 + w for w in range(self.n)]
            batch, ep_m = self._collect_episode_batch(
                policy,
                seeds,
                mix,
                golden=use_golden,
                dr_config=dr_cfg if use_dr else None,
                dr_seed=seed_base + upd * 131,
                rng=rng,
            )
            ema_pr = 0.75 * ema_pr + 0.25 * ep_m["points_rate"]
            # The rollout used the incoming weights. Snapshot them before
            # Adam mutates the parameters; EMA is a training selection proxy.
            if ema_pr > best_pr and upd >= min(3, updates) and upd > 1:
                best_pr = ema_pr
                selection = {
                    "update": upd - 1, "evaluation_batch": upd,
                    "selection": "training_rollout_ema", "best_points_rate": best_pr,
                    "lidar_opponent": self.lidar_opponent,
                }
                best_snapshot = deepcopy(checkpoint_payload(policy, selection))
            upd_m = self._ppo_update(policy, optimizer, batch)

            row = {
                "update": upd,
                "wall_s": round(monotonic() - t0, 1),
                "use_dr": int(use_dr),
                "ema_points_rate": round(ema_pr, 4),
                **ep_m,
                **{k: round(v, 5) for k, v in upd_m.items()},
            }
            history.append(row)
            print(
                f"[PPO {upd:02d}/{updates}] gold={int(use_golden)} dr={int(use_dr)} "
                f"W/L/T={ep_m['wins']}/{ep_m['losses']}/{ep_m['ties']} "
                f"pr={ep_m['points_rate']:.3f} ema={ema_pr:.3f} "
                f"ret={ep_m['mean_return']:+.2f} sw={ep_m['switches_per_game']:.1f} "
                f"fouls={ep_m['foul_events']} ent={upd_m['ent']:.3f} ({row['wall_s']}s)",
                flush=True,
            )

            if upd % save_every == 0 or upd == updates:
                meta = {
                    "update": upd, "best_points_rate": best_pr, "ema_points_rate": ema_pr,
                    "lidar_opponent": self.lidar_opponent,
                }
                # Keep the best model, RNG state and log in the atomic last
                # checkpoint so an interruption cannot mix different updates.
                payload = checkpoint_payload(policy, meta)
                payload.update(
                    protocol=protocol, optimizer=optimizer.state_dict(), history=history, best_snapshot=best_snapshot,
                    numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(self.device),
                )
                save_payload(ckpt_last, payload)
                publish_training_files()

        if best_snapshot is None:
            best_snapshot = checkpoint_payload(policy, {
                "update": updates, "selection": "last_update_without_followup_rollout",
                "lidar_opponent": self.lidar_opponent,
            })
            publish_training_files()
        elif start_upd == updates:
            # Recover a last checkpoint committed just before the derived files.
            publish_training_files()
        best_pol, _ = load_checkpoint(ckpt_best, device=self.device)
        export_onnx(best_pol, out_dir / "policy_best.onnx")
        return ckpt_best, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("strategy_v2/results/ppo_generalist"))
    p.add_argument("--nworld", type=int, default=48)
    p.add_argument("--updates", type=int, default=32)
    p.add_argument("--seed", type=int, default=5100000)
    p.add_argument("--init", type=Path, default=None)
    p.add_argument("--bc-batches", type=int, default=2)
    p.add_argument("--no-lidar", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args()
    runner = PPORunner(nworld=a.nworld, lidar_opponent=not a.no_lidar)
    runner.train(
        a.out,
        updates=a.updates,
        init_checkpoint=a.init,
        seed_base=a.seed,
        bc_batches=a.bc_batches,
        resume=not a.no_resume,
    )


if __name__ == "__main__":
    main()
