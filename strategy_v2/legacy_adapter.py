"""Adapters to pit frozen historical win_lab controllers directly against Strategy V2 inside ArenaV2."""
import json
from pathlib import Path
import numpy as np
import warp as wp

from win_lab.device_policy import FEATURES as LEGACY_FEATURES, POLICY_ID, DevicePolicy
from win_lab.learned_gate import EXPERTS, FEATURES as GATE_FEATURES, GatePolicy
from win_lab.live_device import read_model


ROOT = Path(__file__).resolve().parent.parent
FROZEN_ADAPTIVE = ROOT / "win_lab" / "results" / "device_campaign" / "best_adaptive.json"
FROZEN_GATE = ROOT / "win_lab" / "results" / "learned_gate" / "frozen_gate.json"


@wp.kernel(enable_backward=False)
def _copy_side_cmd(src: wp.array2d(dtype=float), dst: wp.array2d(dtype=float), side_mask: wp.array2d(dtype=int)):
    w, side = wp.tid()
    if side_mask[w, side] != 0:
        dst[w, 2 * side] = src[w, 2 * side]
        dst[w, 2 * side + 1] = src[w, 2 * side + 1]


class LegacyAgentPool:
    """Runs frozen win_lab DevicePolicy (including switch_gate_race / raid / poach / etc.)
    or learned_gate GatePolicy on whichever (world, side) slots are assigned to them.
    """

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.n = int(nworld)
        self.policy = DevicePolicy(self.n, device=device)
        self.tmp_cmd = wp.zeros((self.n, 4), dtype=float, device=self.dev)
        self.side_mask = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self._gate_policy = None
        self._gate_mask = wp.zeros((self.n, 2), dtype=int, device=self.dev)
        self._gate_models = None
        self._gate_indices = wp.full((self.n, 2), -1, dtype=int, device=self.dev)
        self._load_frozen_specs()

    def _load_frozen_specs(self):
        self.frozen_adaptive_spec = None
        if FROZEN_ADAPTIVE.is_file():
            self.frozen_adaptive_spec = read_model(FROZEN_ADAPTIVE)
            if self.frozen_adaptive_spec[0] != "switch_gate_race":
                raise ValueError("Frozen CEM baseline name disagrees with legacy_switch_gate_race")
        self.frozen_gate_spec = None
        if FROZEN_GATE.is_file():
            spec = json.loads(FROZEN_GATE.read_text(encoding="utf8"))
            if tuple(spec["features"]) != GATE_FEATURES or tuple(spec["experts"]) != EXPERTS:
                raise ValueError("Frozen ES baseline has incompatible feature or expert order")
            coeffs = np.asarray(spec["coefficients"], dtype=np.float32)
            if coeffs.shape != (len(EXPERTS), len(GATE_FEATURES)) or not np.isfinite(coeffs).all():
                raise ValueError("Invalid frozen ES coefficients")
            self.frozen_gate_spec = coeffs

    def configure(self, assignments):
        """assignments: list of length nworld of (red_name_or_None, white_name_or_None).

        Supported names:
          - "legacy_switch_gate_race": frozen CEM champion from device_campaign/best_adaptive.json
          - "legacy_learned_gate": frozen ES gate from learned_gate/frozen_gate.json
          - "legacy_<policy_name>": any named win_lab policy with neutral weights (e.g. legacy_raid, legacy_poach)
        """
        if len(assignments) != self.n or any(len(pair) != 2 for pair in assignments):
            raise ValueError(f"Expected {self.n} pairs of legacy assignments")
        ids = np.full((self.n, 2), POLICY_ID["direct"], dtype=np.int32)
        weights = np.full((self.n, 2, len(LEGACY_FEATURES)), 0.5, dtype=np.float32)
        mask = np.zeros((self.n, 2), dtype=np.int32)
        gmask = np.zeros((self.n, 2), dtype=np.int32)
        gidx = np.full((self.n, 2), -1, dtype=np.int32)
        need_gate = False

        for w, pair in enumerate(assignments):
            for side in range(2):
                name = pair[side]
                if not name:
                    continue
                if name == "legacy_switch_gate_race":
                    if self.frozen_adaptive_spec is None:
                        raise FileNotFoundError(f"Missing {FROZEN_ADAPTIVE}")
                    policy_name, policy_weights = self.frozen_adaptive_spec
                    ids[w, side] = POLICY_ID[policy_name]
                    weights[w, side] = policy_weights
                    mask[w, side] = 1
                elif name == "legacy_learned_gate":
                    if self.frozen_gate_spec is None:
                        raise FileNotFoundError(f"Missing {FROZEN_GATE}")
                    gmask[w, side] = 1
                    gidx[w, side] = 0
                    need_gate = True
                elif name.startswith("legacy_"):
                    pname = name[len("legacy_"):]
                    if pname not in POLICY_ID:
                        raise ValueError(f"Unknown legacy policy: {name}")
                    ids[w, side] = POLICY_ID[pname]
                    mask[w, side] = 1
                else:
                    raise ValueError(f"LegacyAgentPool received non-legacy name: {name}")

        self.policy.policy_ids.assign(ids)
        self.policy.weights.assign(weights)
        self.side_mask.assign(mask)
        self._has_device = bool(mask.any())
        self.policy.reset()

        self._has_gate = need_gate
        self._gate_mask.assign(gmask)
        if need_gate:
            if self._gate_policy is None:
                self._gate_models = wp.array(self.frozen_gate_spec[None], dtype=float, device=self.dev)
                styles = wp.zeros((self.n, 2), dtype=int, device=self.dev)
                self._gate_policy = GatePolicy(styles, self._gate_indices, self._gate_models)
            self._gate_indices.assign(gidx)
            self._gate_policy.reset()

    def step(self, arena, golden: bool = False):
        if self._has_device:
            self.tmp_cmd.zero_()
            self.policy.control(
                arena.legacy_cars,
                arena.legacy_pieces,
                arena.ticks,
                self.tmp_cmd,
                golden=golden,
                active=arena.active,
            )
            wp.launch(_copy_side_cmd, (self.n, 2), [self.tmp_cmd, arena.cmd, self.side_mask], device=self.dev)
        if self._has_gate and self._gate_policy is not None:
            self.tmp_cmd.zero_()
            self._gate_policy.control(
                arena.legacy_cars,
                arena.legacy_pieces,
                arena.ticks,
                self.tmp_cmd,
                golden=golden,
                active=arena.active,
            )
            wp.launch(_copy_side_cmd, (self.n, 2), [self.tmp_cmd, arena.cmd, self._gate_mask], device=self.dev)
