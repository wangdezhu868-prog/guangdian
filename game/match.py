"""Realtime single-match host. Physics uses the training arena's MJCF at 200 Hz.

Public coordinates are field millimetres with +y down. Only the referee and
renderer see the full board. Bots receive noisy local measurements every 150 ms.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random

import mujoco as mj
import numpy as np

from arena import Arena, Config, STARTS, TEAMS, in_goal
from perception import LocalObserver
from strategy_v2.exit_live import DynamicLivePolicy
from strategy_v2.portable_runtime import PhaseLivePolicy
from win_lab.warp_match import DT, field_mjcf


RESULTS = Path(__file__).resolve().parents[1] / "strategy_v2" / "results"
BR2 = RESULTS / "psro_league/br_round_2/policy_best.onnx"
PPO = RESULTS / "ppo_generalist/policy_best.onnx"
KINDS = ("king", "rook", "horse", "cannon", "elephant", "advisor", "pawn")
GLYPHS = [dict(zip(KINDS, text)) for text in ("帅车马炮相仕兵", "将车马炮象士卒")]
PLAYERS = ("human", "br2", "tree", "trail", "ppo", "raid")
SUBSTEPS = round(.02 / DT)
POLICY_INTERVAL = round(.15 / DT)
LIMITS = [round(seconds / DT) for seconds in (120, 60)]
SPAWNS = np.array([STARTS[t] for t in TEAMS]) * .001
TOP_SPEED = .65
DRAG = .32 * 9.81
DISC_INERTIA = .5 * .030 * .0335**2
MAX_TORQUE = DRAG * .030 * 2 * .0335 / 3


def _bounded(x, y, cap):
    length = math.hypot(x, y)
    if not math.isfinite(length):
        return (0., 0.)
    if length > cap:
        return x * cap / length, y * cap / length
    return x, y


class _Bot:
    def __init__(self, side, mode):
        self.team = TEAMS[side]
        if mode in ("ppo", "raid"):
            self.controller = PhaseLivePolicy(
                self.team, regular_model=PPO if mode == "ppo" else "v2_exile_raider", golden_model=PPO)
        else:
            gate = "static"
            weights = None
            if mode in ("tree", "trail"):
                directory = RESULTS / "dynamic_guard"
                if mode == "trail":
                    directory /= "trail"
                gate = json.loads((directory / "selection.json").read_text("utf8"))["gate"]
                weights = json.loads((directory / "weights.json").read_text("utf8"))
            self.controller = DynamicLivePolicy(
                self.team, regular_model=BR2, golden_model=PPO, gate=gate, weights=weights)

    def reset(self, golden, seed):
        self.controller.reset(golden=golden)
        self.camera = LocalObserver(self.team, seed)
        self.radar = random.Random(seed ^ 0x81B3)

    def decide(self, scene):
        # Follow the project camera's 5 Hz acquisition, occlusion and dropout.
        previous = self.camera.last_frame
        local = self.camera.observe(scene)
        own = local.cars[self.team]
        visible = local.cars.get(self.camera.other)
        packet = dict(units="mm", frame="field", time_s=scene.time,
                      pieces=[vars(p) for p in local.pieces])
        xy = speed = None
        if not scene.golden and self.radar.random() >= .02:
            # Same measurement noise as strategy_v2.arena_v2._navigation_v2.
            target = scene.cars[self.camera.other]
            noise = self.radar.gauss
            xy = (min(2850., max(150., target.x + noise(0, 15))),
                  min(1850., max(150., target.y + noise(0, 15))))
            speed = tuple(max(-900., min(900., v + noise(0, 40))) for v in (target.vx, target.vy))
        result = self.controller.command(
            packet, own_xy=(own.x, own.y), elapsed_s=scene.time,
            new_cam=self.camera.last_frame != previous,
            tracker_opponent_xy=xy, tracker_opponent_vxy=speed,
            camera_opponent_xy=None if visible is None else (visible.x, visible.y))
        return _bounded(result["vx_m_s"], result["vy_m_s"], TOP_SPEED), result["action"]


class Match:
    """One game, including any number of independent golden-goal periods.

    The server owns wall-clock pauses and countdowns. Calling step() advances
    four 5 ms substeps, or fewer at the instant of a golden goal.
    """

    def __init__(self, config):
        self.seed = int(config.get("seed", 1))
        self.players = [config.get("red", "human"), config.get("white", "br2")]
        if any(mode not in PLAYERS for mode in self.players):
            raise ValueError("未知的参赛模式")
        masses = [float(config.get(team + "Mass", 2200)) for team in TEAMS]
        if any(not 0 < grams < 2500 for grams in masses):
            raise ValueError("检录质量须大于 0 克且小于 2500 克")
        self.masses = [mass / 1000. for mass in masses]
        self.model = mj.MjModel.from_xml_string(field_mjcf())
        self.data = mj.MjData(self.model)
        for name, kg in zip(TEAMS, self.masses):
            body = self.model.body(name)
            body.inertia[:] *= kg / body.mass[0]
            body.mass[0] = kg
        mj.mj_setConst(self.model, self.data)
        self._positions = self.data.qpos[:4].reshape(2, 2)
        self._velocity = self.data.qvel[:4].reshape(2, 2)
        self._discs = self.data.qpos[4:].reshape(32, 3)
        self._disc_velocity = self.data.qvel[4:].reshape(32, 3)
        self._disc_forces = self.data.qfrc_applied[4:].reshape(32, 3)
        self.bots = [None if mode == "human" else _Bot(i, mode)
                     for i, mode in enumerate(self.players)]
        self._rng = random.Random(self.seed)
        self.winner = None
        self.reason = ""
        self.round = 0
        self.reset_count = 0
        self.regulation_score = None
        self._new_period()

    def _new_period(self):
        golden = bool(self.round)
        self.phase = "gold" if golden else "regular"
        self.ticks = 0
        self.limit = LIMITS[golden]
        self.period_seed = self._rng.randrange(2**32) if golden else self.seed
        self.scene = Arena(seed=self.period_seed, golden=golden,
                           config=Config(car_width=300., car_height=300.))
        self.penalties = [0, 0]
        self.warnings = [0, 0]
        mj.mj_resetData(self.model, self.data)
        self._positions[:] = SPAWNS
        self.labels = []
        for row, p in zip(self._discs, self.scene.pieces):
            row[:] = p.x * .001, p.y * .001, 0
            side = TEAMS.index(p.team)
            self.labels.append((side, GLYPHS[side][p.kind], p.value))
        self._reset_control()

    def _reset_control(self):
        self._jam_ticks = 0
        self.reset_blocked = False
        self._policy_due = self.ticks
        self.command = [(0., 0.), (0., 0.)]
        self.actions = ["human" if bot is None else "ready" for bot in self.bots]
        for i, bot in enumerate(self.bots):
            if bot:
                bot.reset(self.round > 0, self.period_seed * 2 + i + self.reset_count * 65536)

    def _decide(self):
        self.scene.time = self.ticks * DT
        for i, team in enumerate(TEAMS):
            car = self.scene.cars[team]
            car.x, car.y = self._positions[i] * 1000.
            car.vx, car.vy = self._velocity[i] * 1000.
        for p, (x, y, _) in zip(self.scene.pieces, self._discs):
            p.x, p.y = x * 1000., y * 1000.
        for i, bot in enumerate(self.bots):
            if bot:
                self.command[i], self.actions[i] = bot.decide(self.scene)
        self._policy_due += POLICY_INTERVAL

    def _physics(self, parked=None):
        # Native equivalent of win_lab.warp_match._drive: isotropic force
        # limit, dry sliding and torsional friction, no velocity sign flips.
        d = self.data
        for i, ((x, y), (vx, vy), kg) in enumerate(zip(self.command, self._velocity, self.masses)):
            dx, dy = x - vx, y - vy
            scale = 0. if parked is not None else kg * min(1 / .035, 1.8 / max(1e-8, math.hypot(dx, dy)))
            d.qfrc_applied[2*i] = dx * scale
            d.qfrc_applied[2*i+1] = dy * scale
        v, f = self._disc_velocity, self._disc_forces
        speed = np.hypot(v[:, 0], v[:, 1])
        drag = -.030 * DRAG / np.maximum(speed, DRAG * DT)
        f[:, 0] = v[:, 0] * drag
        f[:, 1] = v[:, 1] * drag
        f[:, 2] = np.clip(v[:, 2] * (-DISC_INERTIA / DT), -MAX_TORQUE, MAX_TORQUE)
        mj.mj_step(self.model, d)
        if parked is not None:
            self._positions[:] = parked
            self._velocity.fill(0)

    def _goals(self):
        return [bool(in_goal(x*1000., y*1000., TEAMS[side]))
                for (x, y, _), (side, _, _) in zip(self._discs, self.labels)]

    def _score(self, goals):
        result = [-p for p in self.penalties]
        for inside, (side, _, value) in zip(goals, self.labels):
            if inside:
                result[side] += value
        return result

    def _finish(self, side, reason):
        self.phase, self.winner, self.reason = "finished", side, reason
        self.data.qvel.fill(0)
        self.command = [(0., 0.), (0., 0.)]
        self.actions = ["stop", "stop"]

    def _end_regular(self):
        # Park both cars at the horn. Let only the disks coast to rest.
        parked = self._positions.copy()
        self._velocity.fill(0)
        for _ in range(round(2.0 / DT)):
            self._physics(parked)
            if np.max(np.abs(self._disc_velocity[:, :2])) < .0005:
                break
        self.regulation_score = self._score(self._goals())
        red, white = self.regulation_score
        if red != white:
            self._finish(int(white > red), "常规赛得分胜出")
        else:
            self.round += 1
            self._new_period()

    def _check_gold(self):
        sides = {label[0] for label, inside in zip(self.labels, self._goals()) if inside}
        if len(sides) == 1:
            self._finish(sides.pop(), "金球先入")
        elif sides or self.ticks >= self.limit:
            r, w = self.masses
            if r != w:
                self._finish(int(w < r), "同时进球，检录质量较轻" if sides else "金球未分胜负，检录质量较轻")
            else:
                self.round += 1
                self._new_period()
        else:
            return False
        return True

    def _check_jam(self):
        # ArenaV2's two-sided contact/stall proxy. A lone stalled car never resets.
        touching = np.max(np.abs(self._positions[0]-self._positions[1])) <= .302
        jam = (touching and all(math.hypot(*v) < .008 for v in self._velocity)
               and all(math.hypot(*u) > .05 for u in self.command))
        self._jam_ticks = self._jam_ticks + 1 if jam else 0
        if self._jam_ticks >= round(2.5 / DT):
            self.judge("reset", 0)
            self._jam_ticks = 0
            return True
        return False

    def step(self, inputs):
        if self.phase == "finished":
            return
        for i, bot in enumerate(self.bots):
            if bot is None:
                x, y = _bounded(float(inputs[i][0]), float(inputs[i][1]), 1.)
                self.command[i] = TOP_SPEED*x, TOP_SPEED*y
        for _ in range(SUBSTEPS):
            if self.ticks >= self._policy_due:
                self._decide()
            self._physics()
            self.ticks += 1
            if self.round:
                if self._check_gold():
                    return
            elif self.ticks >= self.limit:
                self._end_regular()
                return
            if self._check_jam():
                return

    def judge(self, action, side=0):
        """Apply an explicit referee ruling. Reset preserves the board and clock."""
        if self.phase == "finished":
            return False
        if action == "reset":
            # Never materialize a car through a disk already on a starting pad.
            for spawn in SPAWNS:
                offset = np.maximum(0., np.abs(self._discs[:, :2]-spawn)-.150)
                if np.any(np.hypot(offset[:, 0], offset[:, 1]) < .0335):
                    self.reset_blocked = True
                    return False
            self._positions[:] = SPAWNS
            self._velocity.fill(0)
            self.reset_count += 1
            self._reset_control()
            return True
        if side not in (0, 1):
            raise ValueError("裁判判定必须指定红方或白方")
        if action == "warning":
            self.warnings[side] += 1
            if self.warnings[side] > 1:
                self.penalties[side] += 5
        elif action == "penalty":
            self.penalties[side] += 5
        elif action == "loss":
            self._finish(1-side, "裁判判罚对手负")
        else:
            raise ValueError("无效的裁判操作")
        return True

    def state(self):
        goals = self._goals()
        pieces = [[round(x*1000., 4), round(y*1000., 4), round(yaw, 5), *label, int(inside)]
                  for (x, y, yaw), label, inside in zip(self._discs.tolist(), self.labels, goals)]
        cars = [[round(v*1000., 3) for v in (*p, *speed)]
                for p, speed in zip(self._positions.tolist(), self._velocity.tolist())]
        return dict(seed=self.seed, periodSeed=self.period_seed, phase=self.phase, round=self.round,
                    remaining=round((self.limit-self.ticks)*DT, 3), score=self._score(goals),
                    cars=cars, pieces=pieces, actions=self.actions.copy(), winner=self.winner,
                    reason=self.reason, penalties=self.penalties.copy(), warnings=self.warnings.copy(),
                    resetCount=self.reset_count, resetBlocked=self.reset_blocked,
                    regulationScore=None if self.regulation_score is None else self.regulation_score.copy())
