"""Portable onboard runtime (NumPy + ONNX Runtime CPU only).

Drop-in replacement for win_lab.live_device.LivePolicy that runs on Raspberry Pi,
LubanCat RK3588, Jetson, or x86 SBCs without Warp or PyTorch dependencies.
Supports:
  - Stage 1 Hysteresis Switcher ("v2_hysteresis" or any V2 specialist mode)
  - Single exported ONNX GRU-PPO policy (*.onnx)
  - Full Stage 4 PSRO x Deep BPR+ portfolio bundle (bpr_bundle.json)
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import onnxruntime as ort

from strategy_v2.portable.belief import BELIEF_SLOTS, BeliefStateCPU
from strategy_v2.portable.bundle import resolve_member_path
from strategy_v2.portable.hysteresis_switcher import HysteresisSwitcherCPU, V2_MODE_ID
from strategy_v2.portable.obs_builder import build_obs_cpu
from strategy_v2.portable.opponent_model import ARCHETYPES, OpponentModelCPU
from strategy_v2.portable.skills import N_SKILLS, SKILL_NAMES, SkillLibraryCPU


TEAM = {"red": 0, "white": 1, "unknown": -1}


def _finite_pair(name, values):
    try:
        x, y = values
        if not isinstance(values, (str, bytes)) and math.isfinite(x) and math.isfinite(y):
            return float(x), float(y)
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError(f"{name} must contain two finite numbers")


def _field_pose(name, values):
    x, y = _finite_pair(name, values)
    if not (0 <= x <= 3000 and 0 <= y <= 2000):
        raise ValueError(f"{name} outside the 3000 x 2000 mm field")
    return x, y


def _camera_rows(pieces, frame_time, previous_time):
    """Use each exposure once. PieceMap also sends its older, unobserved tracks."""
    rows = []
    for p in pieces:
        try:
            x, y = float(p["x"]), float(p["y"])
            age = float(p.get("age_s", 0.0))
            seen = float(p.get("last_seen", frame_time - age))
            age = max(age, frame_time - seen)
            if not (0 <= x <= 3000 and 0 <= y <= 2000 and 0 <= age <= 2.0):
                continue
            if not (previous_time < seen <= frame_time):
                continue
            # PieceMap.snapshot(now) marks *all* detections unobserved when
            # polled later than exposure. Preserve fresh, unmissed delayed hits.
            if p.get("observed") is False and ("last_seen" not in p or p.get("misses") != 0):
                continue
            team = TEAM.get(p.get("team"), -1)
            if not 0.5 <= float(p.get("team_confidence", 1.0)) <= 1.0:
                team = -1
            value = float(p.get("value") or 0.0)
            if value not in (1, 2, 3, 5, 10) or not 0.5 <= float(p.get("kind_confidence", 1.0)) <= 1.0:
                value = 0.0
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            continue
        rows.append((x, y, team, value, age))
    if len(rows) > BELIEF_SLOTS:
        rows.sort(key=lambda row: row[4])
        rows = rows[:BELIEF_SLOTS]
    return rows


def _camera_coverage(observation):
    """Only count a missing piece where this exposure could have seen its full disc."""
    if "visible_polygon_mm" not in observation:
        return None
    from vision.tracking import _full_disc_in_polygon

    polygon = [_finite_pair("visible_polygon_mm", point)
               for point in observation["visible_polygon_mm"]]
    return _full_disc_in_polygon(polygon, 33.5)


class _ONNXPolicyCPU:
    def __init__(self, onnx_path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        h_shape = self.sess.get_inputs()[1].shape
        self.hidden_dim = int(h_shape[1]) if isinstance(h_shape[1], int) else 128
        self.h = np.zeros((1, self.hidden_dim), dtype=np.float32)

    def reset(self):
        self.h.fill(0.0)

    def step(self, obs: np.ndarray, mask: np.ndarray) -> tuple[int, bool]:
        s_logits, t_logit, _, h_out = self.sess.run(
            None, {"obs": obs.reshape(1, -1).astype(np.float32), "h_in": self.h}
        )
        self.h = h_out
        logits = s_logits[0].copy()
        logits[mask < 0.5] = -1.0e9
        skill = int(np.argmax(logits))
        do_sw = bool(float(t_logit[0, 0]) > 0.0)
        return skill, do_sw


class PortableLivePolicy:
    """Zero-CUDA single-robot controller matching LivePolicy.command() / reset() contract."""

    def __init__(self, team: str, model: str | Path = "v2_hysteresis", *, opponent_source: str = "tracker"):
        if team not in ("red", "white"):
            raise ValueError("team must be 'red' or 'white'")
        self.team_name = team
        if opponent_source not in ("camera", "tracker"):
            raise ValueError("opponent_source must be camera or tracker")
        self.opponent_source = opponent_source
        self.side = TEAM[team]
        self.belief = BeliefStateCPU(self.side)
        self.opp_model = OpponentModelCPU(self.side)
        self.skills = SkillLibraryCPU(self.side)
        self.fallback_switcher = HysteresisSwitcherCPU("v2_hysteresis")
        self.action_filter = None

        self.mode_kind = "v2_mode"
        self.onnx_single: _ONNXPolicyCPU | None = None
        self.bpr_spec: dict | None = None
        self.bpr_models: list[_ONNXPolicyCPU | None] = []
        self.bpr_active_idx = 0
        self.bpr_last_switch = -10.0

        model_str = str(model)
        if model_str in V2_MODE_ID:
            self.mode_kind = "v2_mode"
            self.fallback_switcher = HysteresisSwitcherCPU(model_str)
            self.name = model_str
        elif model_str.endswith(".onnx"):
            self.mode_kind = "onnx"
            self.onnx_single = _ONNXPolicyCPU(Path(model_str))
            self.name = Path(model_str).stem
        elif model_str.endswith(".json"):
            self.mode_kind = "bpr"
            p = Path(model_str)
            self.bpr_spec = json.loads(p.read_text(encoding="utf8"))
            self.name = "psro_bpr_meta"
            entries = self.bpr_spec["portfolio_entries"]
            if tuple(self.bpr_spec.get("archetypes", ARCHETYPES)) != ARCHETYPES:
                raise ValueError("BPR archetype order differs from the opponent model")
            best = self.bpr_spec["archetype_best_member"]
            robust = self.bpr_spec.get("robust_member_idx", 0)
            if len(best) != len(ARCHETYPES) or not all(
                isinstance(i, int) and 0 <= i < len(entries) for i in [*best, robust]
            ):
                raise ValueError("Invalid BPR portfolio member index")
            for entry in entries:
                if entry["kind"] == "nn":
                    op = resolve_member_path(p, entry, "onnx_path")
                    self.bpr_models.append(_ONNXPolicyCPU(op))
                elif entry["kind"] == "v2_mode" and entry["mode"] == "v2_hysteresis":
                    self.bpr_models.append(None)
                else:
                    raise ValueError(f"Unsupported BPR member: {entry.get('name')}")
            self.bpr_active_idx = int(self.bpr_spec.get("robust_member_idx", 0))
        else:
            raise ValueError(f"Unsupported model specification: {model}")

        self.golden = False
        self.last_time = -1.0
        self._last_frame_time = -math.inf
        self._partial_view = False
        self.tick_count = 0
        self._last_opp_xy: tuple[float, float] | None = None
        self._last_opp_t = -1.0
        self._last_opp_v = (0.0, 0.0)
        self._last_skill = -1

    def reset(self, *, golden: bool = False):
        self.golden = bool(golden)
        self.last_time = -1.0
        self._last_frame_time = -math.inf
        self._partial_view = False
        self.tick_count = 0
        self._last_opp_xy = None
        self._last_opp_t = -1.0
        self._last_opp_v = (0.0, 0.0)
        self._last_skill = -1
        self.belief.reset()
        self.opp_model.reset()
        self.skills.reset()
        self.fallback_switcher.reset()
        if self.onnx_single is not None:
            self.onnx_single.reset()
        for m in self.bpr_models:
            if m is not None:
                m.reset()
        if self.bpr_spec is not None:
            self.bpr_active_idx = int(self.bpr_spec.get("robust_member_idx", 0))
            self.bpr_last_switch = -10.0

    def command(self, observation: dict, *, own_xy, elapsed_s: float, opponent_xy=None,
                opponent_vxy=None, new_cam: bool = True):
        """Consume field mm poses and optional mm/s opponent velocity. Return m/s.

        Call every 150 ms to reproduce training. Set new_cam=False between
        exposures or provide the capture timestamp in observation["time_s"].
        """
        t0 = perf_counter()
        limit = 60.0 if self.golden else 120.0
        if self.last_time >= limit or (math.isfinite(elapsed_s) and elapsed_s >= limit):
            # Latch at the buzzer, even when the final sensor packet was lost.
            self.last_time = limit
            return {"action": "stop", "skill": None, "vx_m_s": 0.0, "vy_m_s": 0.0, "latency_ms": 0.0}
        if not math.isfinite(elapsed_s) or elapsed_s < 0.0 or elapsed_s <= self.last_time:
            raise ValueError("Use a strictly increasing non-negative match clock; call reset() on new round")
        if observation.get("units") != "mm" or observation.get("frame") != "field":
            raise ValueError("Supply field-frame centers in mm")
        own_xy = _field_pose("own_xy", own_xy)
        if opponent_vxy is not None and opponent_xy is None:
            raise ValueError("opponent_vxy requires opponent_xy")
        frame_time = float(observation.get("time_s", elapsed_s))
        if not math.isfinite(frame_time):
            raise ValueError("time_s must be finite")
        new_cam = new_cam and frame_time > self._last_frame_time
        rows = _camera_rows(observation.get("pieces", []), frame_time, self._last_frame_time) if new_cam else []
        coverage = _camera_coverage(observation) if new_cam else None

        dt = 0.15 if self.last_time < 0.0 else elapsed_s - self.last_time

        # In camera mode the opponent measurement is synchronized to the image.
        # Reusing a frame must neither zero the speed nor move its timestamp.
        camera_only = self.opponent_source == "camera"
        if camera_only and not new_cam:
            if self._last_opp_xy is not None and elapsed_s - self._last_opp_t <= 0.45:
                car_v2 = np.array([*own_xy, *self._last_opp_xy, *self._last_opp_v, 1.0], dtype=np.float32)
            else:
                self._last_opp_xy = None
                car_v2 = np.array([*own_xy, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif opponent_xy is not None:
            ox, oy = _field_pose("opponent_xy", opponent_xy)
            if opponent_vxy is not None:
                ovx, ovy = _finite_pair("opponent_vxy", opponent_vxy)
            elif self._last_opp_xy is not None and 0.02 <= (elapsed_s - self._last_opp_t) <= (0.45 if camera_only else 1.2):
                dt_o = elapsed_s - self._last_opp_t
                raw_vx = (ox - self._last_opp_xy[0]) / dt_o
                raw_vy = (oy - self._last_opp_xy[1]) / dt_o
                ovx = 0.55 * raw_vx + 0.45 * self._last_opp_v[0]
                ovy = 0.55 * raw_vy + 0.45 * self._last_opp_v[1]
            else:
                ovx, ovy = 0.0, 0.0
            ovx = min(900.0, max(-900.0, ovx))
            ovy = min(900.0, max(-900.0, ovy))
            self._last_opp_xy = (ox, oy)
            self._last_opp_t = elapsed_s
            self._last_opp_v = (ovx, ovy)
            car_v2 = np.array([own_xy[0], own_xy[1], ox, oy, ovx, ovy, 1.0], dtype=np.float32)
        else:
            if camera_only:
                self._last_opp_xy = None
                self._last_opp_v = (0.0, 0.0)
            car_v2 = np.array([own_xy[0], own_xy[1], -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        if new_cam:
            self._last_frame_time = frame_time
            self._partial_view = coverage is not None
        elif self._partial_view:
            # Don't refresh either goal between alternating single-camera exposures.
            coverage = lambda x, y: False
        tracks, summary = self.belief.update(
            car_v2, rows, new_cam=new_cam, dt_control=dt, coverage=coverage,
        )
        post, kin = self.opp_model.update(car_v2, summary, dt_control=dt)

        # Refresh routes and the fallback's score memory every control tick.
        # Only the GRU and portfolio selection advance on even ticks.
        self.skills.evaluate(car_v2, tracks, summary, kin, elapsed_s, golden=self.golden)
        if self.mode_kind != "onnx":
            fallback = self.fallback_switcher.select(elapsed_s, self.golden, summary, post, self.skills)
        if self.mode_kind == "v2_mode":
            chosen, do_sw = fallback
        elif self.tick_count % 2 == 0:
            obs, mask = build_obs_cpu(self.side, car_v2, summary, post, kin, self.skills, elapsed_s, self.golden)
            if self.onnx_single is not None:
                chosen, do_sw = self.onnx_single.step(obs, mask)
            else:
                # PSRO x Deep BPR+ online portfolio selection.
                nn_out = {}
                for idx, m in enumerate(self.bpr_models):
                    if m is not None:
                        nn_out[idx] = m.step(obs, mask)
                top_a = int(np.argmax(post))
                conf = float(post[top_a])
                alert = float(kin[7])
                thresh = float(self.bpr_spec.get("exploit_threshold", 0.50))
                robust_i = int(self.bpr_spec.get("robust_member_idx", 0))
                target_m = int(self.bpr_spec["archetype_best_member"][top_a]) if (conf >= thresh and alert < 0.45) else robust_i
                if target_m != self.bpr_active_idx and (elapsed_s - self.bpr_last_switch) >= 4.0:
                    self.bpr_active_idx = target_m
                    self.bpr_last_switch = elapsed_s
                if self.bpr_active_idx in nn_out:
                    chosen, do_sw = nn_out[self.bpr_active_idx]
                else:
                    chosen, do_sw = fallback
            self._last_skill = chosen
        else:
            chosen, do_sw = self._last_skill, False

        # Optional per-tick arbitration after route refresh, before committing motion.
        if self.action_filter is not None:
            self.new_cam = bool(new_cam)
            chosen, do_sw = self.action_filter(car_v2, summary, post, kin, elapsed_s, chosen, do_sw)
        vx, vy = self.skills.execute(car_v2, kin, elapsed_s, chosen, do_sw)
        self.last_time = elapsed_s
        self.tick_count += 1
        latency_ms = (perf_counter() - t0) * 1000.0
        top_arch = int(np.argmax(post))
        act_sk = self.skills.exec_skill
        result = {
            "action": SKILL_NAMES[act_sk] if 0 <= act_sk < N_SKILLS else "midfield_cruise",
            "skill": SKILL_NAMES[act_sk] if 0 <= act_sk < N_SKILLS else None,
            "vx_m_s": round(float(vx), 5),
            "vy_m_s": round(float(vy), 5),
            "opp_archetype_top": ARCHETYPES[top_arch],
            "opp_conf": round(float(post[top_arch]), 3),
            "belief_margin": round(float(summary[2]), 2),
            "voi_peak": round(float(summary[10:16].max()), 3),
            "latency_ms": round(latency_ms, 3),
        }
        if self.bpr_spec is not None:
            result["bpr_member"] = self.bpr_spec["portfolio_entries"][self.bpr_active_idx]["name"]
        return result


def _bank_ready(side, own_xy, summary, threshold, elapsed_s=0., after_s=0.):
    """Local goal EV and estimated lead. Never read the simulator's score."""
    depth = own_xy[0] if side == 0 else 3000.0 - own_xy[0]
    return (elapsed_s >= after_s and depth < 480.0 and abs(own_xy[1] - 1000.0) <= 260.0
            and float(summary[0]) >= threshold and float(summary[2]) > 0.0)


class PhaseLivePolicy:
    """BR2 with independent tracking in regulation, PPO camera mode in gold.

    Defaults are relative to the extracted control package. The caller signals
    the referee's new round and handles early stops. Optional banking waits
    at the current delivery position until reset or the regulation buzzer.
    """

    def __init__(self, team: str, *, regular_model="models/psro_br_2.onnx",
                 golden_model="models/ppo_generalist.onnx", bank_threshold=None,
                 bank_after_s: float = 0.0):
        if bank_threshold not in (None, 4, 8, 14):
            raise ValueError("Use a tested bank_threshold (4, 8, 14) or None")
        self.bank_threshold = bank_threshold
        if not math.isfinite(bank_after_s) or not 0.0 <= bank_after_s < 120.0:
            raise ValueError("bank_after_s must be in [0, 120)")
        self.bank_after_s = float(bank_after_s)
        self.regular = PortableLivePolicy(team, regular_model, opponent_source="tracker")
        self.sprint = PortableLivePolicy(team, golden_model, opponent_source="camera")
        self.reset()

    def reset(self, *, golden: bool = False):
        self.golden = bool(golden)
        self.hold_since = None
        self.regular.reset(golden=False)
        self.sprint.reset(golden=True)

    def command(self, observation: dict, *, own_xy, elapsed_s: float, new_cam: bool = True,
                tracker_opponent_xy=None, tracker_opponent_vxy=None, camera_opponent_xy=None):
        policy = self.sprint if self.golden else self.regular
        result = policy.command(
            observation, own_xy=own_xy, elapsed_s=elapsed_s, new_cam=new_cam,
            opponent_xy=camera_opponent_xy if self.golden else tracker_opponent_xy,
            opponent_vxy=None if self.golden else tracker_opponent_vxy,
        )
        result["phase"] = "golden" if self.golden else "regulation"
        result["opponent_source"] = policy.opponent_source
        if self.bank_threshold is not None and not self.golden and result["action"] != "stop":
            if self.hold_since is None and _bank_ready(
                policy.side, own_xy, policy.belief.summary, self.bank_threshold,
                elapsed_s=elapsed_s, after_s=self.bank_after_s
            ):
                self.hold_since = elapsed_s
            if self.hold_since is not None:
                result.update(action="hold_goal", skill=None, vx_m_s=0.0, vy_m_s=0.0,
                              hold_since_s=self.hold_since)
        return result


def benchmark_cpu(model: str, packet_path: Path, iters: int = 500):
    if iters <= 0:
        raise ValueError("iters must be positive")
    packet = json.loads(packet_path.read_text(encoding="utf8"))
    bot = PortableLivePolicy("red", model=model)
    bot.reset(golden=False)
    # Warmup
    for i in range(20):
        bot.command(packet, own_xy=(200.0 + i * 5.0, 1800.0 - i * 4.0), opponent_xy=(2600.0 - i * 6.0, 400.0 + i * 4.0), elapsed_s=0.15 * (i + 1))
    bot.reset(golden=False)
    times = []
    for i in range(iters):
        tick = i % 800
        if tick == 0 and i:
            bot.reset(golden=False)
        t_sim = tick * 0.15
        res = bot.command(
            packet,
            own_xy=(350.0 + (i % 40) * 15.0, 1000.0 + ((i % 20) - 10) * 12.0),
            opponent_xy=(2400.0 - (i % 30) * 18.0, 950.0),
            elapsed_s=t_sim,
        )
        times.append(res["latency_ms"])
    arr = np.asarray(times, dtype=np.float64)
    stats = {
        "model": str(model),
        "iters": iters,
        "p50_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="v2_hysteresis", help="v2 mode name, .onnx policy, or bpr_bundle.json")
    p.add_argument("--packet", type=Path, default=Path("vision_net/sample_plan_input.json"))
    p.add_argument("--team", choices=("red", "white"), default="red")
    p.add_argument("--own", type=float, nargs=2, default=(200.0, 1800.0))
    p.add_argument("--opponent", type=float, nargs=2, default=(2800.0, 200.0))
    p.add_argument("--elapsed", type=float, default=1.0)
    p.add_argument("--benchmark-cpu", action="store_true")
    p.add_argument("--bench", type=int, metavar="ITERS", help="Alias for --benchmark-cpu --iters ITERS")
    p.add_argument("--iters", type=int, default=500)
    a = p.parse_args()
    if a.benchmark_cpu or a.bench is not None:
        benchmark_cpu(a.model, a.packet, a.iters if a.bench is None else a.bench)
    else:
        bot = PortableLivePolicy(a.team, model=a.model)
        packet = json.loads(a.packet.read_text(encoding="utf8"))
        print(json.dumps(bot.command(packet, own_xy=a.own, opponent_xy=a.opponent, elapsed_s=a.elapsed), indent=2))


if __name__ == "__main__":
    main()
