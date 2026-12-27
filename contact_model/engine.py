"""Flat four-sided car on a planar field. External units are mm, kg, seconds."""
from dataclasses import dataclass
from math import ceil, hypot, inf, isfinite, sqrt
from pathlib import Path
import sys

try:
    import pymunk
except ModuleNotFoundError as err:
    if err.name != "pymunk":
        raise
    wheel_dir = Path(__file__).resolve().parent / ".deps"
    if not wheel_dir.is_dir():
        raise ModuleNotFoundError("Install contact_model/requirements.txt to use the Pymunk arena") from err
    sys.path.insert(0, str(wheel_dir))
    import pymunk

from arena import Arena as RuleArena, Config as BaseConfig, HEIGHT, RADIUS, TEAMS, WIDTH, in_goal


@dataclass(frozen=True)
class Config(BaseConfig):
    car_width: float = 300.
    car_height: float = 300.
    car_mass: float = 1.8
    piece_mass: float = .030
    plate_mu: float = .45       # Effective plate-to-disc coefficient
    ground_mu: float = .32      # Effective disc-to-floor coefficient
    disc_mu: float = .30        # Effective disc-to-disc coefficient
    wall_mu: float = .30        # Effective disc-to-wall coefficient
    physics_hz: int = 120
    solver_iterations: int = 24

    def __post_init__(self):
        super().__post_init__()
        if not all(isfinite(v) and v>0 for v in (self.car_mass,self.piece_mass,self.ground_mu)):
            raise ValueError("Masses and ground friction must be positive")
        if self.car_mass>=2.5:
            raise ValueError("Competition car mass must be below 2.5 kg")
        if not all(isfinite(v) and v>=0 for v in (self.plate_mu,self.disc_mu,self.wall_mu)):
            raise ValueError("Contact friction must be nonnegative")
        if not isinstance(self.physics_hz,int) or self.physics_hz < 60:
            raise ValueError("Use at least 60 physics substeps/s")


class Arena(RuleArena):
    def __init__(self, seed=0, mirror=False, config=None, *, golden=False):
        super().__init__(seed, mirror, config or Config(), golden=golden)
        if not isinstance(self.config, Config):
            raise TypeError("Use contact_model.Config for the Pymunk arena")
        self.rebuild()

    def rebuild(self):
        """Load edited car/piece positions into a fresh world; clears contact caches."""
        c = self.config
        space = self.space = pymunk.Space()
        space.iterations = c.solver_iterations
        space.collision_slop = .06
        space.collision_bias = (1-.55)**120
        disk_coefficient = sqrt(c.disc_mu) if c.disc_mu else 1.
        if c.disc_mu == 0:
            def frictionless(arbiter, _space, _data):
                arbiter.friction = 0.
            space.on_collision(1,1,pre_solve=frictionless)
        corners = [(0,0),(WIDTH,0),(WIDTH,HEIGHT),(0,HEIGHT)]
        for a,b in zip(corners,corners[1:]+corners[:1]):
            wall = pymunk.Segment(space.static_body,a,b,0.)
            wall.elasticity = 0.
            wall.friction = c.wall_mu/disk_coefficient
            space.add(wall)

        self._pieces = []
        for piece in self.pieces:
            disc = pymunk.Body(c.piece_mass, pymunk.moment_for_circle(c.piece_mass,0,RADIUS))
            disc.position = piece.x,piece.y
            shape = pymunk.Circle(disc,RADIUS)
            shape.collision_type = 1
            shape.friction = disk_coefficient
            shape.elasticity = 0.
            # Pymunk's upstream tank demo uses a zero-bias, force-limited
            # pivot for planar drag. The rotational cap uses a uniform disk.
            linear = pymunk.PivotJoint(space.static_body,disc,(0,0),(0,0))
            linear.max_bias = 0.
            linear.max_force = c.ground_mu*c.piece_mass*9810.
            rotary = pymunk.SimpleMotor(space.static_body,disc,0.)
            rotary.max_force = linear.max_force * (2*RADIUS/3)
            space.add(disc,shape,linear,rotary)
            self._pieces.append(disc)

        self._cars = []
        self._controls = []
        self._drives = []
        self._ignored_cars = set()
        for team in TEAMS:
            car = self.cars[team]
            body = pymunk.Body(c.car_mass,inf)
            body.position,body.velocity = (car.x,car.y),(car.vx,car.vy)
            shape = pymunk.Poly.create_box(body,(c.car_width,c.car_height))
            shape.friction = c.plate_mu/disk_coefficient
            shape.elasticity = 0.
            shape.collision_type = 2
            actuator = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            actuator.position = body.position
            drive = pymunk.PivotJoint(actuator,body,(0,0),(0,0))
            drive.max_bias = 0.
            drive.max_force = c.car_mass*c.max_accel
            space.add(body,shape,actuator,drive)
            self._cars.append(body)
            self._controls.append(actuator)
            self._drives.append(drive)

    def _publish_state(self):
        for piece,body in zip(self.pieces,self._pieces):
            piece.x,piece.y = body.position
        for team,body in zip(TEAMS,self._cars):
            car = self.cars[team]
            car.x,car.y = body.position
            car.vx,car.vy = body.velocity

    def ignore_car(self, team):
        """Disable a car's collisions for a partial-observation planning rollout."""
        if team not in TEAMS:
            raise ValueError("Expected red or white")
        for shape in self._cars[TEAMS.index(team)].shapes:
            shape.filter = pymunk.ShapeFilter(mask=0)
        self._ignored_cars.add(team)

    def pieces_settled(self, tol_mm_s=.5):
        """Whether all center speeds are below tolerance; disk scoring needs translation only."""
        if not isfinite(tol_mm_s) or tol_mm_s<0:
            raise ValueError("Speed tolerance must be finite and nonnegative")
        return all(body.velocity.length <= tol_mm_s for body in self._pieces)

    def _settle(self):
        """At the whistle lock car poses; allow only passive disk motion to die out."""
        for reference,body,drive in zip(self._controls,self._cars,self._drives):
            reference.velocity = (0,0)
            self.space.remove(drive)
            body.body_type = pymunk.Body.KINEMATIC
            body.velocity = (0,0)
        # A free disc at speed v takes v/(mu*g) seconds to stop. Allow additional
        # time for contacts to settle and detect failure rather than reporting a
        # regulation score while the board is still moving.
        peak = max((body.velocity.length for body in self._pieces),default=0.)
        budget_s = max(3.,2*peak/(self.config.ground_mu*9810.)+1)
        for _ in range(ceil(budget_s*self.config.physics_hz)):
            if self.pieces_settled():
                return
            self.space.step(1/self.config.physics_hz)
        if not self.pieces_settled():
            raise RuntimeError("The passive board has not settled under the configured friction")

    def step(self, red, white, dt=None):
        if self.finished:
            return
        cfg = self.config
        dt = cfg.dt if dt is None else float(dt)
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        dt = min(dt,self.limit-self.time)
        commands = []
        for command in (red,white):
            if len(command)!=2 or not all(isfinite(x) for x in command):
                raise ValueError("Expected finite (vx, vy) in mm/s")
            vx,vy = command
            speed = hypot(vx,vy)
            factor = min(1.,cfg.max_speed/speed) if speed else 1.
            commands.append((vx*factor,vy*factor))
        for control,velocity in zip(self._controls,commands):
            control.velocity = velocity
        n = max(1,ceil(dt*cfg.physics_hz-1e-9),ceil(dt*cfg.max_speed/cfg.max_travel))
        h = dt/n
        for _ in range(n):
            self.space.step(h)
            self.time += h
            if self.golden:
                entered = {p.team for p,b in zip(self.pieces,self._pieces)
                           if p.grounded and in_goal(*b.position,p.team)}
                if entered:
                    self.golden_event = tuple(t for t in TEAMS if t in entered)
                    break
        if self.limit-self.time < 1e-8:
            self.time = self.limit
            self._settle()
        self._publish_state()
        a,b = self.cars["red"],self.cars["white"]
        close = abs(a.x-b.x)<=cfg.car_width+.5 and abs(a.y-b.y)<=cfg.car_height+.5
        jam = (not self._ignored_cars and close and all(hypot(car.vx,car.vy)<8 for car in (a,b))
               and all(hypot(*cmd)>50 for cmd in commands))
        self._mutual_stall = self._mutual_stall+dt if jam else 0.
        if self._mutual_stall>=cfg.mutual_stall_seconds and not self.finished:
            self.reset_mutual_jam()

    def reset_mutual_jam(self):
        super().reset_mutual_jam()
        for team,body,reference in zip(TEAMS,self._cars,self._controls):
            car = self.cars[team]
            body.position = reference.position = car.x,car.y
            body.velocity = reference.velocity = 0,0
            self.space.reindex_shapes_for_body(body)
