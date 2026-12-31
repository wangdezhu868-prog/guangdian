"""Use the competition policy on CUDA with an onboard, field-frame observation."""
import argparse
import json
import math
from pathlib import Path

import warp as wp

from win_lab.device_policy import ACTIONS, FEATURES, POLICY_ID, POLICY_NAMES, DevicePolicy


TEAM = {"red": 0, "white": 1, "unknown": -1}
DEFAULT_MODEL = Path(__file__).with_name("results") / "device_campaign" / "best_adaptive.json"


@wp.kernel
def _load_tracks(rows: wp.array2d(dtype=wp.float32), count: int, team: int,
                 obs: wp.array4d(dtype=wp.float32)):
    # Uncertain labels stay unknown. If short-term association produced excess
    # tracks, retain the 32 freshest valid tracks; break age ties by input order.
    i = wp.tid()
    if i >= count:
        return
    x = rows[i, 0]
    y = rows[i, 1]
    age = rows[i, 4]
    if x < 0.0 or x > 3000.0 or y < 0.0 or y > 2000.0 or age < 0.0 or age > 2.0:
        return
    rank = int(0)
    for j in range(count):
        valid = (rows[j, 0] >= 0.0 and rows[j, 0] <= 3000.0
                 and rows[j, 1] >= 0.0 and rows[j, 1] <= 2000.0
                 and rows[j, 4] >= 0.0 and rows[j, 4] <= 2.0)
        if valid and (rows[j, 4] < age or (rows[j, 4] == age and j < i)):
            rank += 1
    if rank < 32:
        obs[0, team, rank, 0] = x
        obs[0, team, rank, 1] = y
        obs[0, team, rank, 2] = wp.where(rows[i, 5] >= 0.5, rows[i, 2], -1.0)
        obs[0, team, rank, 3] = wp.where(rows[i, 6] >= 0.5, rows[i, 3], 0.0)
        obs[0, team, rank, 4] = age


def read_model(path):
    model = json.loads(Path(path).read_text(encoding="utf8"))
    if tuple(model["features"]) != tuple(FEATURES):
        raise ValueError("Feature order does not match the installed policy")
    if model["policy_name"] not in POLICY_ID:
        raise ValueError("Unrecognized policy name")
    weights = model["weights"]
    if len(weights) != len(FEATURES) or not all(math.isfinite(x) and 0 <= x <= 1 for x in weights):
        raise ValueError("Invalid normalized feature weights")
    return model["policy_name"], weights


class LivePolicy:
    """One car, one finite round. Inputs and outputs are in field coordinates."""
    def __init__(self, team, model=None, *, policy_name="adaptive_balanced", weights=None):
        if team not in ("red", "white"):
            raise ValueError("Choose red or white")
        if model is not None:
            policy_name, weights = read_model(model)
        if weights is None:
            weights = [0.5] * len(FEATURES)
        if len(weights) != len(FEATURES) or not all(math.isfinite(x) and 0 <= x <= 1 for x in weights):
            raise ValueError("Invalid normalized feature weights")
        if not wp.is_cuda_available():
            raise RuntimeError("Install the project CUDA environment; CUDA is required")
        self.device = wp.get_device("cuda:0")
        self.team = TEAM[team]
        self.name = policy_name
        ids = wp.array([[POLICY_ID[policy_name]]*2], dtype=wp.int32, device=self.device)
        weights_gpu = wp.array([[weights, weights]], dtype=wp.float32, device=self.device)
        self.policy = DevicePolicy(1, policy_ids=ids, weights=weights_gpu, device=self.device)
        self.obs = wp.empty((1, 2, 32, 5), dtype=wp.float32, device=self.device)
        self.cars = wp.empty((1, 2, 4), dtype=wp.float32, device=self.device)
        self.ticks = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.cmd = wp.zeros((1, 4), dtype=wp.float32, device=self.device)
        self.last_time = -1.
        self.golden = False

    def reset(self, *, golden=False):
        self.policy.reset()
        self.last_time = -1.
        self.golden = bool(golden)

    def command(self, observation, *, own_xy, elapsed_s, opponent_xy=None):
        """Accept a PieceMap snapshot or a single YOLO field packet; no referee state."""
        if observation.get("units") != "mm" or observation.get("frame") != "field":
            raise ValueError("Supply field-frame centers in mm")
        if not math.isfinite(elapsed_s) or elapsed_s < 0 or elapsed_s <= self.last_time:
            raise ValueError("Use an increasing match clock; reset on a new round")
        for pose in (own_xy, opponent_xy):
            if pose is not None and (len(pose) != 2 or not all(math.isfinite(x) for x in pose)):
                raise ValueError("A pose must have two finite coordinates in mm")
        if own_xy is None:
            raise ValueError("Supply this car's measured position")
        limit = 60 if self.golden else 120
        if elapsed_s >= limit:
            self.last_time = elapsed_s
            return {"action":"stop", "vx_m_s":0., "vy_m_s":0.}
        rows = []
        for p in observation["pieces"]:
            # Convert an external wire message into a GPU buffer. Routing, target
            # selection, freshness filtering and velocity computation run on CUDA.
            color = TEAM[p.get("team","unknown")]
            row = [p["x"], p["y"], color, p.get("value") or 0., p.get("age_s",0.),
                   p.get("team_confidence",1.), p.get("kind_confidence",1.)]
            if not all(math.isfinite(x) for x in row):
                raise ValueError("A track contains a non-finite observation")
            rows.append(row)
        self.obs.fill_(-1.)
        if rows:
            raw = wp.array(rows, dtype=wp.float32, device=self.device)
            wp.launch(_load_tracks, len(rows), inputs=[raw,len(rows),self.team,self.obs], device=self.device)
        cars = [[200.,1800.,-1.,-1.], [2800.,200.,-1.,-1.]]
        cars[self.team] = [*own_xy, *(opponent_xy if opponent_xy is not None else (-1.,-1.))]
        self.cars.assign([cars])
        self.ticks.fill_(round(elapsed_s/.005))
        self.policy.control(self.cars,self.obs,self.ticks,self.cmd,golden=self.golden)
        self.last_time = elapsed_s
        i = 2*self.team
        v = self.cmd.numpy()[0]
        a = int(self.policy.actions.numpy()[0,self.team])
        expert = int(self.policy.expert_ids.numpy()[0,self.team])
        return {"action":ACTIONS[a] if a >= 0 else "idle", "expert":POLICY_NAMES[expert] if expert>=0 else None,
                "vx_m_s":float(v[i]), "vy_m_s":float(v[i+1])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path, help="PieceMap snapshot or vision_net.infer field packet")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--team", choices=("red","white"), default="red")
    p.add_argument("--own", type=float, nargs=2, required=True, metavar=("X_MM","Y_MM"))
    p.add_argument("--opponent", type=float, nargs=2)
    p.add_argument("--elapsed", type=float, default=0.)
    p.add_argument("--golden", action="store_true")
    args = p.parse_args()
    bot = LivePolicy(args.team,args.model)
    bot.reset(golden=args.golden)
    packet = json.loads(args.packet.read_text(encoding="utf8"))
    print(json.dumps(bot.command(packet,own_xy=args.own,elapsed_s=args.elapsed,opponent_xy=args.opponent)))


if __name__ == "__main__":
    main()
