"""Compact Recurrent GRU-PPO + Option-Critic Hierarchical Policy Network.

Architecture (inspired by CleanRL + DeepMind Science Robotics 2024 + Option-Critic):
  LayerNorm(122) -> Linear(122, 128) -> SiLU -> GRUCell(128, 128) ->
    - skill_head: Linear(128, 12)   (masked categorical over feasible 4-face skills)
    - term_head:  Linear(128, 1)    (Bernoulli switch/termination gate)
    - value_head: Linear(128, 1)    (critic baseline V(s, h))

Total weights: ~118K params (~470 KB FP32 ONNX, < 0.35 ms CPU inference via ONNX Runtime).
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

from strategy_v2.obs_builder import OBS_DIM
from strategy_v2.skills import N_SKILLS


HIDDEN_DIM = 128


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class GRUHRLPolicy(nn.Module):
    """Recurrent Option-Critic actor-critic selecting (skill_id, do_switch)."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden_dim: int = HIDDEN_DIM, n_skills: int = N_SKILLS):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_skills = int(n_skills)

        self.norm = nn.LayerNorm(self.obs_dim)
        self.enc = nn.Sequential(
            _ortho_init(nn.Linear(self.obs_dim, self.hidden_dim)),
            nn.SiLU(),
            _ortho_init(nn.Linear(self.hidden_dim, self.hidden_dim)),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        for name, p in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, 1.0)
            elif "bias" in name:
                nn.init.constant_(p, 0.0)

        self.skill_head = _ortho_init(nn.Linear(self.hidden_dim, self.n_skills), std=0.01)
        # Initialize termination gate bias negative (-2.5) so options stay persistent early in RL.
        self.term_head = _ortho_init(nn.Linear(self.hidden_dim, 1), std=0.01, bias=-2.5)
        self.value_head = _ortho_init(nn.Linear(self.hidden_dim, 1), std=1.0)

    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        return torch.zeros((batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_step(self, obs: torch.Tensor, h: torch.Tensor):
        """Single-step forward for both GPU rollout and stateless ONNX export."""
        x = self.enc(self.norm(obs))
        h_next = self.gru(x, h)
        skill_logits = self.skill_head(h_next)
        term_logit = self.term_head(h_next).squeeze(-1)
        value = self.value_head(h_next).squeeze(-1)
        return skill_logits, term_logit, value, h_next

    def act(self, obs: torch.Tensor, mask: torch.Tensor, h: torch.Tensor, deterministic: bool = False):
        skill_logits, term_logit, value, h_next = self.forward_step(obs, h)
        masked_logits = skill_logits.masked_fill(mask < 0.5, -1.0e9)
        dist_s = Categorical(logits=masked_logits)
        dist_t = Bernoulli(logits=term_logit)
        if deterministic:
            skill = torch.argmax(masked_logits, dim=-1)
            term = (term_logit > 0.0).to(torch.int64)
        else:
            skill = dist_s.sample()
            term = dist_t.sample().to(torch.int64)
        logp_s = dist_s.log_prob(skill)
        logp_t = dist_t.log_prob(term.to(torch.float32))
        return skill, term, logp_s, logp_t, value, h_next

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,       # [T, B, obs_dim]
        mask_seq: torch.Tensor,      # [T, B, n_skills]
        h0: torch.Tensor,            # [B, hidden_dim]
        skill_seq: torch.Tensor,     # [T, B] int64
        term_seq: torch.Tensor,      # [T, B] int64
        done_seq: torch.Tensor,      # [T, B] float32 (1.0 if step started a new episode)
    ):
        T, B, _ = obs_seq.shape
        h = h0
        logp_s_list = []
        logp_t_list = []
        ent_s_list = []
        ent_t_list = []
        val_list = []
        for t in range(T):
            h = h * (1.0 - done_seq[t].unsqueeze(-1))
            s_logits, t_logit, val, h = self.forward_step(obs_seq[t], h)
            masked = s_logits.masked_fill(mask_seq[t] < 0.5, -1.0e9)
            ds = Categorical(logits=masked)
            dt = Bernoulli(logits=t_logit)
            logp_s_list.append(ds.log_prob(skill_seq[t]))
            logp_t_list.append(dt.log_prob(term_seq[t].to(torch.float32)))
            ent_s_list.append(ds.entropy())
            ent_t_list.append(dt.entropy())
            val_list.append(val)
        return (
            torch.stack(logp_s_list, dim=0),
            torch.stack(logp_t_list, dim=0),
            torch.stack(ent_s_list, dim=0),
            torch.stack(ent_t_list, dim=0),
            torch.stack(val_list, dim=0),
        )


class _ONNXStepWrapper(nn.Module):
    def __init__(self, policy: GRUHRLPolicy):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor):
        s_logits, t_logit, value, h_out = self.policy.forward_step(obs, h_in)
        return s_logits, t_logit.unsqueeze(-1), value.unsqueeze(-1), h_out


def checkpoint_payload(policy: GRUHRLPolicy, metadata: dict | None = None):
    return {
        "obs_dim": policy.obs_dim,
        "hidden_dim": policy.hidden_dim,
        "n_skills": policy.n_skills,
        "state_dict": policy.state_dict(),
        "metadata": metadata or {},
    }


def save_payload(path: Path, payload: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_checkpoint(path: Path, policy: GRUHRLPolicy, metadata: dict | None = None):
    save_payload(path, checkpoint_payload(policy, metadata))


def load_checkpoint(path: Path, device: str = "cuda:0") -> tuple[GRUHRLPolicy, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    policy = GRUHRLPolicy(
        obs_dim=int(payload.get("obs_dim", OBS_DIM)),
        hidden_dim=int(payload.get("hidden_dim", HIDDEN_DIM)),
        n_skills=int(payload.get("n_skills", N_SKILLS)),
    ).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, payload.get("metadata", {})


def export_onnx(policy: GRUHRLPolicy, onnx_path: Path):
    """Export single-step recurrent GRU policy to portable CPU ONNX (opset 17)."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_copy = GRUHRLPolicy(policy.obs_dim, policy.hidden_dim, policy.n_skills).cpu()
    cpu_copy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
    cpu_copy.eval()
    wrapper = _ONNXStepWrapper(cpu_copy)
    dummy_obs = torch.zeros((1, policy.obs_dim), dtype=torch.float32)
    dummy_h = torch.zeros((1, policy.hidden_dim), dtype=torch.float32)
    tmp = onnx_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(tmp),
        input_names=["obs", "h_in"],
        output_names=["skill_logits", "term_logit", "value", "h_out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tmp.replace(onnx_path)
    return onnx_path
