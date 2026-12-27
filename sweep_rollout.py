"""Predict a complete approach and push against a stationary observed opponent."""

import math

import numpy as np

from arena import Arena as LegacyArena, Car, Piece, STARTS
from strategy import distance_to_goal, in_goal, value_arrays


def rollout(scene, team, pos, opponent, plan, config, remaining):
    """Run the approach and push against the observed stationary opponent."""
    other = "white" if team == "red" else "red"
    # Previous league scripts pass their original config explicitly; new
    # callers use the Munk2D rigid-body model selected by contact_model.Config.
    from contact_model import Arena as ContactArena, Config as ContactConfig
    physical = isinstance(config, ContactConfig)
    world = (ContactArena if physical else LegacyArena)(config=config)
    # Contact depends only on geometry. Identities/probabilities stay in the observation.
    world.pieces = [Piece(p["id"], team, "pawn", p["x"], p["y"]) for p in scene]
    world.cars = {team: Car(*pos), other: Car(*(opponent if opponent is not None else STARTS[other]))}
    if physical:
        world.limit = remaining
        world.rebuild()
        if opponent is None:
            world.ignore_car(other)
    elif opponent is None:
        raise ValueError("Legacy contact model requires an opponent pose")
    initial = np.array([[p.x, p.y] for p in world.pieces], dtype=float).reshape(-1, 2)
    moved = np.zeros(len(scene), dtype=bool)
    leg = 0
    last_progress, last_distance = 0., math.inf
    path = plan["route"]
    while world.time < min(remaining, plan["eta_s"] * 2.0 + 2.0) - 1e-8 and leg < len(path):
        car = world.cars[team]
        dx, dy = path[leg][0] - car.x, path[leg][1] - car.y
        distance = math.hypot(dx, dy)
        if distance < 12:
            leg += 1
            last_progress, last_distance = world.time, math.inf
            continue
        if distance < last_distance - 6.0:
            last_progress, last_distance = world.time, distance
        if world.time - last_progress > 1.0:
            break
        dt = min(.07, remaining-world.time)
        # Decelerate for each waypoint, including the end of the stroke.
        speed = min(config.max_speed, math.sqrt(2 * config.max_accel * distance), distance / dt)
        command = (dx / distance * speed, dy / distance * speed)
        world.step(command if team == "red" else (0, 0), command if team == "white" else (0, 0), dt)
        current = np.array([[p.x, p.y] for p in world.pieces], dtype=float).reshape(-1, 2)
        moved |= np.linalg.norm(current-initial, axis=1) > 2.
    while world.time < remaining-1e-8 and (
            math.hypot(world.cars[team].vx, world.cars[team].vy) > .5 or
            (physical and not world.pieces_settled())):
        world.step((0, 0), (0, 0), min(.05, remaining-world.time))
    final = np.array([[p.x, p.y] for p in world.pieces], dtype=float).reshape(-1, 2)
    moved |= np.linalg.norm(final-initial, axis=1) > 2.
    own, opp = value_arrays(scene, team)
    def delta(side, weights):
        change = in_goal(*final.T, side).astype(float) - in_goal(*initial.T, side)
        return float(change @ weights)
    own_delta, opp_delta = delta(team, own), delta(other, opp)
    progress = float((distance_to_goal(*initial.T, team)-distance_to_goal(*final.T, team)) @ own)
    return {
        "own_delta": round(own_delta, 3), "opponent_delta": round(opp_delta, 3),
        "margin_delta": round(own_delta-opp_delta, 3),
        "margin_per_s": round((own_delta-opp_delta) / max(.1, world.time), 3),
        "seconds": round(world.time, 2), "reached_endpoint": leg == len(path),
        "own_progress_point_mm": round(progress), "moved_ids": [p["id"] for p, flag in zip(scene, moved) if flag],
        "end_positions": [[p.id, round(p.x, 1), round(p.y, 1)] for p in world.pieces],
    }
