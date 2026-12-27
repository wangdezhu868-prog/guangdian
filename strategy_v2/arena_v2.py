"""Extended CUDA-only MuJoCo Warp arena with 360-deg 2D LiDAR opponent tracking,
referee compliance monitoring, domain randomization, and fast in-place reset.

Reuses win_lab.warp_match rigid-body MJCF geometry without modifying frozen win_lab files.
"""
from dataclasses import dataclass
import mujoco
import mujoco_warp as mjw
import warp as wp

from win_lab.device_arena import (
    SUBSTEPS, TRACKS, _blocked, _car_mm, _finish, _fov, _gold_board,
    _layout, _new_frame, _scoring, _settled, _stop_at_end, _tracks,
)
from win_lab.warp_match import (
    DISKS, DT, NCON, NJ, NQ, _goals, _peak_all_steps, _pin_cars, field_mjcf,
)


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Per-world physical and perceptual perturbations for Sim-to-Real robustness."""
    floor_mu_min: float = 0.24
    floor_mu_max: float = 0.40
    max_speed_min: float = 0.55
    max_speed_max: float = 0.72
    lateral_scale_min: float = 0.75
    lateral_scale_max: float = 1.00
    drive_scale_min: float = 0.80
    drive_scale_max: float = 1.15
    cam_drop_min: float = 0.05
    cam_drop_max: float = 0.18
    noise_scale_min: float = 1.00
    noise_scale_max: float = 2.00
    delay_prob: float = 0.35


@wp.kernel(enable_backward=False)
def _sample_dr(
    dr_seed: int,
    layout_seeds: wp.array(dtype=int),
    enabled: int,
    floor_mu_min: float, floor_mu_max: float,
    max_speed_min: float, max_speed_max: float,
    lat_min: float, lat_max: float,
    drive_min: float, drive_max: float,
    cam_drop_min: float, cam_drop_max: float,
    noise_min: float, noise_max: float,
    delay_prob: float,
    dr_params: wp.array2d(dtype=float),
    dr_delay: wp.array(dtype=int),
):
    w = wp.tid()
    if enabled == 0:
        dr_params[w, 0] = 0.32   # floor friction mu
        dr_params[w, 1] = 0.65   # max speed (m/s)
        dr_params[w, 2] = 1.00   # mecanum lateral (Y) traction/speed multiplier
        dr_params[w, 3] = 1.00   # drive force multiplier
        dr_params[w, 4] = 0.09   # camera miss probability
        dr_params[w, 5] = 1.00   # pose/piece/lidar noise multiplier
        dr_delay[w] = 0
        return
    # The same layout and trial seed must see the same perturbation when
    # colors swap, even if the two games occupy different batch positions.
    rng = wp.rand_init(dr_seed, layout_seeds[w])
    dr_params[w, 0] = wp.randf(rng, floor_mu_min, floor_mu_max)
    dr_params[w, 1] = wp.randf(rng, max_speed_min, max_speed_max)
    dr_params[w, 2] = wp.randf(rng, lat_min, lat_max)
    dr_params[w, 3] = wp.randf(rng, drive_min, drive_max)
    dr_params[w, 4] = wp.randf(rng, cam_drop_min, cam_drop_max)
    dr_params[w, 5] = wp.randf(rng, noise_min, noise_max)
    dr_delay[w] = int(wp.randf(rng) < delay_prob)


@wp.kernel(enable_backward=False)
def _drive_v2(
    velocity: wp.array2d(dtype=wp.float32),
    force: wp.array2d(dtype=wp.float32),
    command: wp.array2d(dtype=wp.float32),
    stopped: wp.array(dtype=wp.int32),
    dr_params: wp.array2d(dtype=wp.float32),
):
    w, obj = wp.tid()
    if obj < 2:
        k = obj * 2
        v = wp.vec2(velocity[w, k], velocity[w, k + 1])
        target = wp.vec2(command[w, k], command[w, k + 1])
        error = target - v
        lat_scale = dr_params[w, 2]
        drive_scale = dr_params[w, 3]
        max_accel = 1.8 * drive_scale
        a = error * wp.min(1.0 / 0.035, max_accel / wp.max(wp.length(error), 1.0e-8))
        # Mecanum lateral (Y) roller traction scaling.
        a = wp.vec2(a[0], a[1] * lat_scale)
        if stopped[w] != 0:
            a = wp.vec2(0.0, 0.0)
        force[w, k] = 1.8 * a[0]
        force[w, k + 1] = 1.8 * a[1]
    else:
        k = 4 + (obj - 2) * 3
        mu = dr_params[w, 0]
        v = wp.vec2(velocity[w, k], velocity[w, k + 1])
        f = -v * (0.030 * wp.min(1.0 / DT, (mu * 9.81) / wp.max(wp.length(v), 1.0e-8)))
        spin = velocity[w, k + 2]
        inertia = 0.5 * 0.030 * 0.0335 * 0.0335
        max_torque = mu * 0.03 * 9.81 * 2.0 * 0.0335 / 3.0
        force[w, k] = f[0]
        force[w, k + 1] = f[1]
        force[w, k + 2] = wp.clamp(-spin * inertia / DT, -max_torque, max_torque)


@wp.kernel(enable_backward=False)
def _limit_and_delay_cmd(
    cmd_in: wp.array2d(dtype=float),
    cmd_prev: wp.array2d(dtype=float),
    cmd_exec: wp.array2d(dtype=float),
    active: wp.array(dtype=int),
    dr_params: wp.array2d(dtype=float),
    dr_delay: wp.array(dtype=int),
    health: wp.array(dtype=int),
):
    w, side = wp.tid()
    k = side * 2
    req = wp.vec2(cmd_in[w, k], cmd_in[w, k + 1])
    if not wp.isfinite(req):
        wp.atomic_or(health, w, 2)
        req = wp.vec2(0.0, 0.0)
    vmax = dr_params[w, 1]
    lat_scale = dr_params[w, 2]
    req = wp.vec2(req[0], wp.clamp(req[1], -vmax * lat_scale, vmax * lat_scale))
    req = req * wp.min(1.0, vmax / wp.max(wp.length(req), 1.0e-8))
    if active[w] == 0:
        req = wp.vec2(0.0, 0.0)
    if dr_delay[w] != 0:
        out = wp.vec2(cmd_prev[w, k], cmd_prev[w, k + 1])
        if active[w] == 0:
            out = wp.vec2(0.0, 0.0)
        cmd_exec[w, k] = out[0]
        cmd_exec[w, k + 1] = out[1]
    else:
        cmd_exec[w, k] = req[0]
        cmd_exec[w, k + 1] = req[1]
    cmd_prev[w, k] = req[0]
    cmd_prev[w, k + 1] = req[1]


@wp.kernel(enable_backward=False)
def _navigation_v2(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    seeds: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    lidar_opponent: wp.array2d(dtype=int),
    shared_localization: int,
    dr_params: wp.array2d(dtype=float),
    cars_v2: wp.array3d(dtype=float),
    legacy_cars: wp.array3d(dtype=float),
    camera_ticks: wp.array2d(dtype=int),
):
    w, side = wp.tid()
    if active[w] == 0:
        return
    t = ticks[w]
    nscale = dr_params[w, 5]
    own = _car_mm(q, w, side)
    other = _car_mm(q, w, 1 - side)

    # Update legacy 5 Hz camera-rate navigation buffer identically to DeviceArena.
    if _new_frame(t):
        rng_leg = wp.rand_init(seeds[w], t * 128 + side * 64 + 32)
        for j in range(2):
            legacy_cars[w, side, j] = wp.clamp(
                own[j] + 12.0 * nscale * wp.randn(rng_leg),
                150.0,
                2850.0 - float(j) * 1000.0,
            )
            legacy_cars[w, side, j + 2] = -1.0
            if _fov(own, other):
                legacy_cars[w, side, j + 2] = wp.clamp(
                    other[j] + 12.0 * nscale * wp.randn(rng_leg),
                    150.0,
                    2850.0 - float(j) * 1000.0,
                )

    if lidar_opponent[w, side] == 0:
        # Both competitors receive exactly the same camera-rate positions.
        # Estimate velocity only from consecutive visible noisy observations.
        if not _new_frame(t):
            return
        prev_tick = camera_ticks[w, side]
        visible = legacy_cars[w, side, 2] >= 0.0
        for j in range(2):
            pos = legacy_cars[w, side, j + 2]
            speed = float(0.0)
            if visible and prev_tick >= 0 and t > prev_tick:
                dt = float(t - prev_tick) * DT
                diff = (pos - cars_v2[w, side, j + 2]) / dt
                speed = wp.clamp(0.55 * diff + 0.45 * cars_v2[w, side, j + 4], -900.0, 900.0)
            cars_v2[w, side, j] = legacy_cars[w, side, j]
            cars_v2[w, side, j + 2] = pos
            cars_v2[w, side, j + 4] = speed
        cars_v2[w, side, 6] = float(visible)
        camera_ticks[w, side] = wp.where(visible, t, -1)
        return

    # Simulated LiDAR tracker provides noisy poses and velocity at control rate.
    rng = wp.rand_init(seeds[w], t * 192 + side * 96 + 7)
    own_x = wp.clamp(own[0] + 10.0 * nscale * wp.randn(rng), 150.0, 2850.0)
    own_y = wp.clamp(own[1] + 10.0 * nscale * wp.randn(rng), 150.0, 1850.0)
    cars_v2[w, side, 0] = wp.where(shared_localization != 0, legacy_cars[w, side, 0], own_x)
    cars_v2[w, side, 1] = wp.where(shared_localization != 0, legacy_cars[w, side, 1], own_y)

    if wp.randf(rng) >= 0.02 * nscale:
        other_v = 1000.0 * wp.vec2(v[w, 2 * (1 - side)], v[w, 2 * (1 - side) + 1])
        pos_sigma = 15.0 * nscale
        vel_sigma = 40.0 * nscale
        cars_v2[w, side, 2] = wp.clamp(other[0] + pos_sigma * wp.randn(rng), 150.0, 2850.0)
        cars_v2[w, side, 3] = wp.clamp(other[1] + pos_sigma * wp.randn(rng), 150.0, 1850.0)
        cars_v2[w, side, 4] = wp.clamp(other_v[0] + vel_sigma * wp.randn(rng), -900.0, 900.0)
        cars_v2[w, side, 5] = wp.clamp(other_v[1] + vel_sigma * wp.randn(rng), -900.0, 900.0)
        cars_v2[w, side, 6] = 1.0
    else:
        cars_v2[w, side, 2] = -1.0
        cars_v2[w, side, 3] = -1.0
        cars_v2[w, side, 4] = 0.0
        cars_v2[w, side, 5] = 0.0
        cars_v2[w, side, 6] = 0.0


@wp.kernel(enable_backward=False)
def _detections_v2(
    q: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=int),
    values: wp.array2d(dtype=int),
    seeds: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    active: wp.array(dtype=int),
    legacy_cars: wp.array3d(dtype=float),
    dr_params: wp.array2d(dtype=float),
    measured: wp.array4d(dtype=float),
):
    w, side, lane = wp.tid()
    t = ticks[w]
    if active[w] == 0 or not _new_frame(t):
        return
    measured[w, side, lane, 0] = -1.0
    rot = wp.rand_init(seeds[w], t * 128 + side * 64 + 33)
    shift = wp.randi(rot, 0, 32)
    stride = 2 * wp.randi(rot, 0, 16) + 1
    i = (shift + stride * lane) % 32
    own = _car_mm(q, w, side)
    other = _car_mm(q, w, 1 - side)
    k = 4 + 3 * i
    p = 1000.0 * wp.vec2(q[w, k], q[w, k + 1])
    if not _fov(own, p) or _blocked(own, p, other):
        return
    rng = wp.rand_init(seeds[w], t * 128 + side * 64 + lane)
    drop_p = dr_params[w, 4]
    nscale = dr_params[w, 5]
    if wp.randf(rng) < drop_p:
        return
    for j in range(2):
        measured[w, side, lane, j] = wp.clamp(
            p[j] + legacy_cars[w, side, j] - own[j] + 14.0 * nscale * wp.randn(rng),
            33.5,
            2966.5 - float(j) * 1000.0,
        )
    team = float(colors[w, i] - 1)
    value = float(values[w, i])
    if wp.randf(rng) < 0.04 * nscale:
        team = -1.0
    if wp.randf(rng) < 0.18 * nscale:
        value = 0.0
    measured[w, side, lane, 2] = team
    measured[w, side, lane, 3] = value


@wp.kernel(enable_backward=False)
def _referee_v2(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    flags: wp.array(dtype=int),
    active: wp.array(dtype=int),
    stall: wp.array(dtype=int),
    stats: wp.array2d(dtype=int),
    ticks: wp.array(dtype=int),
    limit: int,
    initial: wp.array2d(dtype=float),
    health: wp.array(dtype=int),
    pin_streak: wp.array2d(dtype=int),
    foul_counts: wp.array3d(dtype=int),
    step_foul_penalty: wp.array2d(dtype=float),
    live_score: wp.array2d(dtype=int),
    event_q: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=int),
    values: wp.array2d(dtype=int),
):
    w = wp.tid()
    step_foul_penalty[w, 0] = 0.0
    step_foul_penalty[w, 1] = 0.0
    if active[w] == 0:
        return
    for k in range(100):
        if not wp.isfinite(q[w, k]) or not wp.isfinite(v[w, k]):
            wp.atomic_or(health, w, 4)

    # Track instantaneous grounded goal scores for RL shaping (never exposed to policy).
    red_sc = int(0)
    white_sc = int(0)
    moved = int(0)
    for i in range(32):
        k = 4 + 3 * i
        # An early golden goal may precede the end of this 150 ms control
        # interval. Reward and referee must use the same first scoring instant.
        x = wp.where(flags[w] != 0, event_q[w, k], q[w, k])
        y = wp.where(flags[w] != 0, event_q[w, k + 1], q[w, k + 1])
        if wp.length(wp.vec2(x - initial[w, k], y - initial[w, k + 1])) > 0.1:
            moved += 1
        c = colors[w, i]
        if _scoring(x, y, c):
            if c == 1:
                red_sc += values[w, i]
            else:
                white_sc += values[w, i]
    live_score[w, 0] = red_sc
    live_score[w, 1] = white_sc
    stats[w, 1] = wp.max(stats[w, 1], moved)

    if flags[w] != 0:
        active[w] = 0
        return
    # These are contact risk proxies, not an official ruling about intent.
    p0 = wp.vec2(q[w, 0], q[w, 1])
    p1 = wp.vec2(q[w, 2], q[w, 3])
    sep = p1 - p0
    in_contact = wp.abs(sep[0]) <= 0.315 and wp.abs(sep[1]) <= 0.315
    sep_len = wp.max(wp.length(sep), 1.0e-5)
    u01 = sep / sep_len

    for side in range(2):
        k = side * 2
        dir_to_opp = wp.where(side == 0, 1.0, -1.0) * u01
        vc = wp.vec2(cmd[w, k], cmd[w, k + 1])
        vv = wp.vec2(v[w, k], v[w, k + 1])
        cmd_into = wp.dot(vc, dir_to_opp)
        vel_into = wp.dot(vv, dir_to_opp)
        if in_contact and cmd_into > 0.30 and vel_into > 0.22:
            foul_counts[w, side, 0] += 1
            step_foul_penalty[w, side] += 1.5
        if in_contact and cmd_into > 0.12:
            pin_streak[w, side] += 1
            if pin_streak[w, side] >= 4:
                foul_counts[w, side, 1] += 1
                step_foul_penalty[w, side] += 1.5
                pin_streak[w, side] = 0
        else:
            pin_streak[w, side] = 0

    # Count contact in the final control interval, but do not move the cars
    # back to their starting positions after regulation time expires.
    if ticks[w] >= limit:
        active[w] = 0
        return
    touching = wp.abs(q[w, 0] - q[w, 2]) <= 0.302 and wp.abs(q[w, 1] - q[w, 3]) <= 0.302
    for side in range(2):
        k = side * 2
        touching = (
            touching
            and wp.length(wp.vec2(v[w, k], v[w, k + 1])) < 0.008
            and wp.length(wp.vec2(cmd[w, k], cmd[w, k + 1])) > 0.05
        )
    if touching:
        stall[w] += 30
    else:
        stall[w] = 0
    if stall[w] >= 500:
        q[w, 0] = 0.2
        q[w, 1] = 1.8
        q[w, 2] = 2.8
        q[w, 3] = 0.2
        for k in range(4):
            v[w, k] = 0.0
        stall[w] = 0
        stats[w, 0] += 1
        foul_counts[w, 0, 2] += 1
        foul_counts[w, 1, 2] += 1
        step_foul_penalty[w, 0] += 1.0
        step_foul_penalty[w, 1] += 1.0


class ArenaV2:
    """Reusable CUDA MuJoCo Warp arena with fast in-place reset, LiDAR opponent
    tracking, referee compliance monitoring, and optional domain randomization.

    shared_localization=True holds camera self-localization fixed when toggling
    opponent LiDAR. False retains the original radar-enabled training inputs.
    Camera-only runs always use the legacy camera-rate positions.
    """

    def __init__(
        self,
        nworld: int,
        *,
        lidar_opponent: bool = True,
        shared_localization: bool = False,
        dr_config: DomainRandomizationConfig | None = None,
        device: str = "cuda:0",
    ):
        self.dev = wp.get_device(device)
        if not self.dev.is_cuda:
            raise RuntimeError("ArenaV2 requires CUDA hardware")
        if nworld < 1:
            raise ValueError("nworld must be >= 1")
        self.n = int(nworld)
        self._default_lidar = bool(lidar_opponent)
        self.lidar_opponent = self._default_lidar
        self._default_shared_localization = bool(shared_localization)
        self.shared_localization = self._default_shared_localization
        self.dr_config = dr_config
        self.golden = False
        self.max_control_steps = 800
        self._controls = 0
        self._observed = -1
        self._ended = False
        with wp.ScopedDevice(self.dev):
            self._build()

    def _build(self):
        n = self.n
        self.model = mujoco.MjModel.from_xml_string(field_mjcf())
        if (self.model.nq, self.model.nv, self.model.ngeom) != (NQ, NQ, 38):
            raise RuntimeError("Unexpected two-car, 32-disk MJCF layout")
        self.sim = mjw.put_model(self.model)
        self.sim.opt.warn_overflow &= ~(
            mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        )
        self._iteration_flags = int(
            mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        )
        self.seeds = wp.zeros(n, dtype=int)
        self.q0 = wp.zeros((n, NQ), dtype=float)
        self._colors = wp.empty((n, DISKS), dtype=int)
        self._values = wp.empty((n, DISKS), dtype=int)
        self.health = wp.zeros(n, dtype=int)
        self.stall = wp.zeros(n, dtype=int)
        self.stats = wp.zeros((n, 3), dtype=int)
        self.ticks = wp.zeros(n, dtype=int)
        self.active = wp.full(n, 1, dtype=int)
        self._gold = wp.zeros(n, dtype=int)
        self._stop = wp.zeros(n, dtype=int)
        self._ref = wp.zeros((n, 4), dtype=float)
        self.cmd = wp.zeros((n, 4), dtype=float)
        self._cmd_prev = wp.zeros((n, 4), dtype=float)
        self._cmd_exec = wp.zeros((n, 4), dtype=float)
        self.flags = wp.zeros(n, dtype=int)
        self.event_time = wp.zeros(n, dtype=float)
        self._event_q = wp.zeros((n, NQ), dtype=float)
        self._event_v = wp.zeros((n, NQ), dtype=float)
        self.peaks = wp.zeros(3, dtype=int)
        self.score = wp.zeros((n, 2), dtype=int)
        self.live_score = wp.zeros((n, 2), dtype=int)
        self.settled_q = wp.zeros((n, NQ), dtype=float)
        self.winner = wp.full(n, -1, dtype=int)
        self.valid = wp.zeros(n, dtype=int)
        self.last_speed = wp.zeros(n, dtype=float)

        # V2 + legacy observations.
        self.cars_v2 = wp.full((n, 2, 7), -1.0, dtype=float)
        self.legacy_cars = wp.full((n, 2, 4), -1.0, dtype=float)
        self._camera_ticks = wp.full((n, 2), -1, dtype=int)
        self._lidar_mask = wp.full((n, 2), int(self.lidar_opponent), dtype=int)
        self.legacy_pieces = wp.full((n, 2, TRACKS, 5), -1.0, dtype=float)
        self.detections = wp.full((n, 2, DISKS, 4), -1.0, dtype=float)
        self._last = wp.full((n, 2, TRACKS), -1, dtype=int)
        self._misses = wp.zeros((n, 2, TRACKS), dtype=int)

        # Compliance & DR buffers.
        self.dr_params = wp.zeros((n, 6), dtype=float)
        self.dr_delay = wp.zeros(n, dtype=int)
        self._pin_streak = wp.zeros((n, 2), dtype=int)
        self.foul_counts = wp.zeros((n, 2, 3), dtype=int)  # [ram, pin, deadlock]
        self.step_foul_penalty = wp.zeros((n, 2), dtype=float)

        self.data = mjw.make_data(self.model, nworld=n, nconmax=NCON, njmax=NJ)
        # Initialize canonical DR params before graph capture.
        self._apply_dr(dr_seed=0, dr_config=self.dr_config)
        with wp.ScopedCapture(device=self.dev) as capture:
            self._physics()
        self._graph = capture.graph

    def _apply_dr(self, dr_seed: int, dr_config: DomainRandomizationConfig | None):
        cfg = dr_config if dr_config is not None else DomainRandomizationConfig()
        enabled = 1 if dr_config is not None else 0
        wp.launch(
            _sample_dr,
            self.n,
            [
                int(dr_seed),
                self.seeds,
                enabled,
                cfg.floor_mu_min, cfg.floor_mu_max,
                cfg.max_speed_min, cfg.max_speed_max,
                cfg.lateral_scale_min, cfg.lateral_scale_max,
                cfg.drive_scale_min, cfg.drive_scale_max,
                cfg.cam_drop_min, cfg.cam_drop_max,
                cfg.noise_scale_min, cfg.noise_scale_max,
                cfg.delay_prob,
                self.dr_params,
                self.dr_delay,
            ],
            device=self.dev,
        )

    def _physics(self):
        d = self.data
        wp.launch(_drive_v2, (self.n, 34), [d.qvel, d.qfrc_applied, self._cmd_exec, self._stop, self.dr_params], device=self.dev)
        mjw.step(self.sim, d)
        wp.launch(_pin_cars, (self.n, 4), [d.qpos, d.qvel, self._stop, self._ref], device=self.dev)
        wp.launch(
            _goals,
            self.n,
            [d.qpos, d.qvel, self._colors, self._gold, self.flags, self.ticks, self.event_time, self._event_q, self._event_v],
            device=self.dev,
        )
        wp.launch(_peak_all_steps, self.n, [d.nacon, d.nefc, d.overflow, self.peaks], device=self.dev)

    def reset(
        self,
        seeds,
        *,
        golden: bool = False,
        lidar_opponent: bool | list[tuple[bool, bool]] | None = None,
        shared_localization: bool | None = None,
        dr_config: DomainRandomizationConfig | None = None,
        use_default_dr: bool = True,
        dr_seed: int = 0,
    ):
        """Fast in-place reset reusing compiled MJCF data and CUDA graph."""
        if isinstance(seeds, wp.array):
            if seeds.shape != (self.n,) or seeds.dtype != wp.int32 or seeds.device != self.dev:
                raise ValueError(f"Expected CUDA int32 seeds of shape ({self.n},)")
            wp.copy(self.seeds, seeds)
        else:
            if len(seeds) != self.n:
                raise ValueError(f"Expected {self.n} seeds, got {len(seeds)}")
            self.seeds.assign([int(s) for s in seeds])

        # Per-world (red, white) flags keep the opponent sensor fixed when
        # swapping the candidate's color. Reset the mask every period.
        if isinstance(lidar_opponent, list):
            if len(lidar_opponent) != self.n or any(
                len(pair) != 2 or any(type(flag) is not bool for flag in pair) for pair in lidar_opponent
            ):
                raise ValueError("Expected one (red, white) pair of LiDAR flags per world")
            self.lidar_opponent = list(lidar_opponent)
            self._lidar_mask.assign([[int(r), int(w)] for r, w in self.lidar_opponent])
        else:
            self.lidar_opponent = self._default_lidar if lidar_opponent is None else bool(lidar_opponent)
            self._lidar_mask.fill_(int(self.lidar_opponent))
        self.shared_localization = (self._default_shared_localization if shared_localization is None
                                    else bool(shared_localization))
        cfg = self.dr_config if (dr_config is None and use_default_dr) else dr_config
        self.golden = bool(golden)
        self.max_control_steps = 400 if self.golden else 800
        self._controls = 0
        self._observed = -1
        self._ended = False
        self._apply_dr(dr_seed=dr_seed, dr_config=cfg)

        for buf in (
            self.health, self.stall, self.stats, self.ticks, self._stop, self._ref,
            self.cmd, self._cmd_prev, self._cmd_exec, self.flags, self.event_time,
            self._event_q, self._event_v, self.peaks, self.score, self.live_score,
            self.settled_q, self.valid, self.last_speed, self._misses,
            self._pin_streak, self.foul_counts, self.step_foul_penalty,
        ):
            buf.zero_()
        self.active.fill_(1)
        self._gold.fill_(int(self.golden))
        self.winner.fill_(-1)
        self.cars_v2.fill_(-1.0)
        self.legacy_cars.fill_(-1.0)
        self._camera_ticks.fill_(-1)
        self.legacy_pieces.fill_(-1.0)
        self.detections.fill_(-1.0)
        self._last.fill_(-1)

        wp.launch(_layout, self.n, [self.seeds, self.q0, self._colors, self._values, self.health], device=self.dev)
        with wp.ScopedDevice(self.dev):
            mjw.reset_data(self.sim, self.data)
            wp.copy(self.data.qpos, self.q0)
        return self

    def observe(self):
        """Return (cars_v2, detections, legacy_cars, legacy_pieces)."""
        if self._ended:
            raise RuntimeError("The period has ended")
        if self._observed == self._controls:
            return self.cars_v2, self.detections, self.legacy_cars, self.legacy_pieces
        q = self.data.qpos
        v = self.data.qvel
        dims = (self.n, 2)
        wp.launch(
            _navigation_v2,
            dims,
            [q, v, self.seeds, self.ticks, self.active, self._lidar_mask, int(self.shared_localization),
             self.dr_params, self.cars_v2, self.legacy_cars, self._camera_ticks],
            device=self.dev,
        )
        wp.launch(
            _detections_v2,
            (self.n, 2, DISKS),
            [q, self._colors, self._values, self.seeds, self.ticks, self.active, self.legacy_cars, self.dr_params, self.detections],
            device=self.dev,
        )
        wp.launch(
            _tracks,
            dims,
            [q, self.ticks, self.active, self.detections, self.legacy_pieces, self._last, self._misses],
            device=self.dev,
        )
        self._observed = self._controls
        return self.cars_v2, self.detections, self.legacy_cars, self.legacy_pieces

    def step(self):
        if self._ended or self._controls >= self.max_control_steps:
            raise RuntimeError("The scheduled control period has ended")
        wp.launch(
            _limit_and_delay_cmd,
            (self.n, 2),
            [self.cmd, self._cmd_prev, self._cmd_exec, self.active, self.dr_params, self.dr_delay, self.health],
            device=self.dev,
        )
        for _ in range(SUBSTEPS):
            wp.capture_launch(self._graph)
        d = self.data
        wp.launch(
            _referee_v2,
            self.n,
            [
                d.qpos, d.qvel, self._cmd_exec, self.flags, self.active, self.stall,
                self.stats, self.ticks, self.max_control_steps * SUBSTEPS, self.q0,
                self.health, self._pin_streak, self.foul_counts, self.step_foul_penalty,
                self.live_score, self._event_q, self._colors, self._values,
            ],
            device=self.dev,
        )
        self._controls += 1

    def finish(self):
        if self._controls != self.max_control_steps:
            raise RuntimeError("Complete all control cycles before scoring")
        if not self._ended:
            d = self.data
            if not self.golden:
                self._stop.fill_(1)
                self.cmd.zero_()
                self._cmd_exec.zero_()
                wp.launch(_stop_at_end, (self.n, 4), [d.qpos, d.qvel, self._ref], device=self.dev)
                for _ in range(120):
                    for _ in range(5):
                        wp.capture_launch(self._graph)
                    wp.launch(
                        _settled,
                        self.n,
                        [d.qpos, d.qvel, self._colors, self._values, self.stats, self.ticks, self.score, self.last_speed, self.settled_q, self.health],
                        device=self.dev,
                    )
            else:
                wp.launch(
                    _gold_board,
                    self.n,
                    [d.qpos, self._event_q, self.flags, self._colors, self._values, self.score, self.settled_q],
                    device=self.dev,
                )
            wp.launch(
                _finish,
                self.n,
                [
                    int(self.golden), self.flags, self.stats, self.score, self.health,
                    self.peaks, d.overflow, self._iteration_flags, self.n * NCON, self.winner, self.valid,
                ],
                device=self.dev,
            )
            self._ended = True
        return dict(
            score=self.score,
            winner=self.winner,
            gold_mask=self.flags,
            gold_time=self.event_time,
            stats=self.stats,
            valid=self.valid,
            health=self.health,
            peaks=self.peaks,
            foul_counts=self.foul_counts,
            settled_q=self.settled_q,
            disc_colors=self._colors,
            disc_values=self._values,
        )
