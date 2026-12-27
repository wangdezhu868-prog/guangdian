"""Run one regulation bout and save a self-contained, offline interactive replay."""

import argparse
from dataclasses import replace
import html
import json
import math
from pathlib import Path
import random

from arena import Arena as LegacyArena, Config as LegacyConfig, in_goal
from contact_model import Arena, Config
from perception import CameraModel, LocalObserver
from win_lab.players import POLICIES as CONTACT_POLICIES, player
from strategy import Controller as LegacyController


POLICIES = ("rush", "raid", "scatter", "edge", "adaptive")
TEAMS = ("red", "white")


def run_round(seed, red, white, view="local", mirror=False, camera=None, capture=True, config=None,
              engine="pymunk"):
    camera = camera or CameraModel()
    if engine == "pymunk":
        world = Arena(seed=seed, mirror=mirror, config=config or Config())
    elif engine == "legacy":
        world = LegacyArena(seed=seed, mirror=mirror, config=config or LegacyConfig())
    else:
        raise ValueError("Unknown engine")
    observers = [LocalObserver(team, (seed + 1) * 137 + i, camera) for i, team in enumerate(TEAMS)]
    controls = []
    for i, (team, opening) in enumerate(zip(TEAMS,(red,white))):
        if engine == "legacy":
            controls.append(LegacyController(team,opening))
            continue
        result_dir = Path(__file__).parent/"policy_lab"/"results"
        if opening == "nash":
            stats = json.loads((result_dir/"summary.json").read_text(encoding="utf8"))
            opening = random.Random(seed*137+i).choices(stats["order"],weights=stats["train_mixture"])[0]
        elif opening == "linucb":
            from opening_bandit import opening_for
            training = json.loads((result_dir/"bandit_training.json").read_text(encoding="utf8"))
            state = world if view=="ideal" else observers[i].observe(world)
            opening = opening_for(state,team,training)
        controls.append(player(team,opening))
    pieces = [[p.id, p.team, p.kind] for p in world.pieces]
    frames = []
    next_frame = 0.0
    # Half-second replay sampling is independent of the control and physics step.
    while True:
        sensed = [world, world] if view == "ideal" else [o.observe(world) for o in observers]
        commands = [c.control(v) for c, v in zip(controls, sensed)] if not world.finished else None
        if capture and (world.time >= next_frame - 1e-7 or world.finished):
            frame = {
                "t": round(world.time, 3),
                "s": list(world.score()),
                "c": [[round(world.cars[t].x), round(world.cars[t].y)] for t in TEAMS],
                "p": [[round(p.x, 1), round(p.y, 1)] for p in world.pieces],
                "g": [p.id for p in world.pieces if p.grounded and in_goal(p.x, p.y, p.team)],
                "a": [(pack_plan(c.plan,c.waypoint) if engine=="legacy" else pack_stroke(c,s))
                      for c,s in zip(controls,sensed)],
            }
            if view != "ideal":
                frame["v"] = [
                    {"p": [[p.id, round(p.x), round(p.y), p.team, p.kind,
                            round(world.time - p.last_seen, 2)] for p in v.pieces],
                     "c": {k: [round(c.x), round(c.y)] for k, c in v.cars.items()}}
                    for v in sensed
                ]
            frames.append(frame)
            next_frame += 0.5
        if world.finished:
            break
        world.step(*commands)
    return {
        "seed": seed, "policies": [red, white], "view": view, "mirror": mirror, "engine":engine,
        "openings":[getattr(c,"opening",p) for c,p in zip(controls,(red,white))],
        "car": [world.config.car_width, world.config.car_height], "meta": pieces,
        "frames": frames, "score": list(world.score()), "time": world.time
    }


def pack_stroke(controller, state):
    stroke = controller.plan
    if stroke is None:
        return None
    route=stroke.route[controller.index:]
    car=state.cars[controller.team]
    distance=sum(math.dist(a,b) for a,b in zip([(car.x,car.y),*route],route))
    return dict(action=stroke.action,route=route,push_start=stroke.start,push_end=stroke.end,
                piece_ids=stroke.piece_ids,eta_s=round(distance/state.config.max_speed,2))


def pack_plan(plan, waypoint):
    if not plan:
        return None
    result = {}
    for name in ("action", "route", "push_start", "push_end", "piece_ids", "expected_own_delta",
                 "expected_opp_delta", "eta_s", "utility"):
        if name in plan:
            result[name] = plan[name]
    result["route"] = result.get("route", [])[waypoint:]
    if plan.get("rollout"):
        simulation = plan["rollout"]
        result.update(expected_own_delta=simulation["own_delta"],
                      expected_opp_delta=simulation["opponent_delta"],
                      piece_ids=simulation["moved_ids"], eta_s=simulation["seconds"])
    return result


def write_replay(record, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if output.suffix.lower() == ".json":
        output.write_text(payload, encoding="utf-8")
    elif output.suffix.lower() == ".html":
        template = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8")
        output.write_text(template.replace("__MATCH_DATA__", payload.replace("<", r"\u003c"))
                          .replace("__SEED__", html.escape(str(record["seed"]))), encoding="utf-8")
    else:
        raise ValueError("Use an .html or .json output path")


def main():
    parser = argparse.ArgumentParser(description="生成可离线打开的双车常规赛回放")
    parser.add_argument("--engine",choices=("pymunk","legacy"),default="pymunk")
    parser.add_argument("--red",help="Pymunk: " + ", ".join((*CONTACT_POLICIES,"nash","linucb")))
    parser.add_argument("--white",help="Opening policy for white")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--view", choices=("ideal", "local"), default="local")
    parser.add_argument("--range-mm", type=float, default=CameraModel.reach)
    parser.add_argument("--output", default="results/我的回放.html")
    args = parser.parse_args()
    choices=(*CONTACT_POLICIES,"nash","linucb") if args.engine=="pymunk" else POLICIES
    args.red=args.red or ("stage" if args.engine=="pymunk" else "adaptive")
    args.white=args.white or ("direct" if args.engine=="pymunk" else "rush")
    if args.red not in choices or args.white not in choices:
        parser.error(f"Use one of {choices} with the selected engine")
    record = run_round(args.seed, args.red, args.white, args.view, args.mirror,
                       replace(CameraModel(), reach=args.range_mm),engine=args.engine)
    write_replay(record, args.output)
    print(f"{args.red} {record['score'][0]} - {record['score'][1]} {args.white} | {args.output}")


if __name__ == "__main__":
    main()
