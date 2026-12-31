"""CUDA-only batch for fixed-heading matches. SI physics, millimetre observations.

The host supplies seeds and launches steps. It never downloads a round state or
decides a move, a deadlock, a score, or the winner. All result fields stay on CUDA.
"""
import warp as wp
import mujoco
import mujoco_warp as mjw

from win_lab.warp_match import (
    CONTROL_S, DISKS, DT, NCON, NJ, NQ, _drive, _goals, _peak_all_steps,
    _pin_cars, field_mjcf,
)

SUBSTEPS = round(CONTROL_S / DT)
TRACKS = 32


@wp.func
def _value(index: int):
    if index == 0:
        return 10
    if index < 3:
        return 5
    if index < 7:
        return 3
    if index < 11:
        return 2
    return 1


@wp.kernel(enable_backward=False)
def _layout(seeds: wp.array(dtype=int), q: wp.array2d(dtype=float),
            colors: wp.array2d(dtype=int), values: wp.array2d(dtype=int),
            health: wp.array(dtype=int)):
    w = wp.tid()
    seed = seeds[w]
    rng = wp.rand_init(seed)
    q[w, 0] = 0.2
    q[w, 1] = 1.8
    q[w, 2] = 2.8
    q[w, 3] = 0.2
    for i in range(32):
        colors[w, i] = 1 + i // 16
        values[w, i] = _value(i % 16)
    # Fisher–Yates applied jointly to team and value, independent of geometry.
    for p in range(31):
        i = 31 - p
        j = wp.randi(rng, 0, i + 1)
        old_team = colors[w, i]
        old_value = values[w, i]
        colors[w, i] = colors[w, j]
        values[w, i] = values[w, j]
        colors[w, j] = old_team
        values[w, j] = old_value
    # Random sequential packing matches the field and hard-disk constraints.
    # Each paired seed takes exactly the same RNG path for both policy pairings.
    for attempt in range(4):
        placed = int(0)
        for i in range(32):
            found = bool(False)
            for draw in range(2048):
                x = wp.randf(rng, 1.2335, 1.7665)
                y = wp.randf(rng, 0.7335, 1.2665)
                allowed = bool(True)
                for j in range(i):
                    k = 4 + 3 * j
                    dx = x - q[w, k]
                    dy = y - q[w, k+1]
                    if dx*dx + dy*dy < 0.067*0.067:
                        allowed = False
                        break
                if allowed:
                    k = 4 + 3*i
                    q[w, k] = x
                    q[w, k+1] = y
                    q[w, k+2] = 0.0
                    placed += 1
                    found = True
                    break
            if not found:
                break
        if placed == 32:
            if seed % 2 == 1:
                for i in range(32):
                    k = 4 + 3*i
                    q[w,k] = 3.0 - q[w,k]
                    q[w,k+1] = 2.0 - q[w,k+1]
                    colors[w,i] = 3 - colors[w,i]
            return
    wp.atomic_or(health,w,1)


@wp.func
def _fov(eye: wp.vec2, point: wp.vec2):
    d = point - eye
    ax = wp.abs(d[0])
    ay = wp.abs(d[1])
    forward = wp.max(ax, ay) - 150.0
    transverse = wp.min(ax, ay)
    return (forward > 0.0 and transverse <= forward*0.90040404 and
            forward*forward + transverse*transverse <= 1350.0*1350.0)


@wp.func
def _blocked(eye: wp.vec2, point: wp.vec2, enemy: wp.vec2):
    near = float(0.0)
    far = float(1.0)
    for dim in range(2):
        origin = eye[dim] - enemy[dim]
        delta = point[dim] - eye[dim]
        if wp.abs(delta) < 1.e-7:
            if wp.abs(origin) > 150.0:
                return False
        else:
            t1 = (-150.0-origin)/delta
            t2 = (150.0-origin)/delta
            near = wp.max(near, wp.min(t1,t2))
            far = wp.min(far, wp.max(t1,t2))
            if near > far:
                return False
    return near < 1.0 and far > 0.0


@wp.func
def _car_mm(q: wp.array2d(dtype=float), w:int, side:int):
    k = 2*side
    return 1000.0*wp.vec2(q[w,k],q[w,k+1])


@wp.func
def _new_frame(tick:int):
    # 30 physics steps per control tick, 40 per camera exposure (5 Hz).
    return tick == 0 or tick//40 != wp.max(0,tick-30)//40


@wp.kernel(enable_backward=False)
def _navigation(q:wp.array2d(dtype=float), seeds:wp.array(dtype=int), ticks:wp.array(dtype=int),
                active:wp.array(dtype=int), cars:wp.array3d(dtype=float)):
    w,side = wp.tid()
    if active[w] == 0 or not _new_frame(ticks[w]):
        return
    rng = wp.rand_init(seeds[w],ticks[w]*128+side*64+32)
    own = _car_mm(q,w,side)
    other = _car_mm(q,w,1-side)
    for j in range(2):
        cars[w,side,j] = wp.clamp(own[j]+12.0*wp.randn(rng),150.0,2850.0-float(j)*1000.0)
        cars[w,side,j+2] = -1.0
        if _fov(own,other):
            cars[w,side,j+2] = wp.clamp(other[j]+12.0*wp.randn(rng),150.0,2850.0-float(j)*1000.0)


@wp.kernel(enable_backward=False)
def _detections(q:wp.array2d(dtype=float), colors:wp.array2d(dtype=int), values:wp.array2d(dtype=int),
                seeds:wp.array(dtype=int), ticks:wp.array(dtype=int), active:wp.array(dtype=int),
                cars:wp.array3d(dtype=float), measured:wp.array4d(dtype=float)):
    w,side,lane = wp.tid()
    t = ticks[w]
    if active[w] == 0 or not _new_frame(t):
        return
    measured[w,side,lane,0] = -1.0
    # A frame-local permutation keeps detection order independent of persistent disk IDs.
    rot = wp.rand_init(seeds[w],t*128+side*64+33)
    shift = wp.randi(rot,0,32)
    stride = 2*wp.randi(rot,0,16)+1
    i = (shift+stride*lane)%32
    own = _car_mm(q,w,side)
    other = _car_mm(q,w,1-side)
    k = 4+3*i
    p = 1000.0*wp.vec2(q[w,k],q[w,k+1])
    if not _fov(own,p) or _blocked(own,p,other):
        return
    rng = wp.rand_init(seeds[w],t*128+side*64+lane)
    if wp.randf(rng)<0.09:
        return
    for j in range(2):
        measured[w,side,lane,j] = wp.clamp(
            p[j]+cars[w,side,j]-own[j]+14.0*wp.randn(rng),33.5,2966.5-float(j)*1000.0)
    team = float(colors[w,i]-1)
    value = float(values[w,i])
    if wp.randf(rng)<0.04:
        team = -1.0
    if wp.randf(rng)<0.18:
        value = 0.0
    measured[w,side,lane,2] = team
    measured[w,side,lane,3] = value


@wp.kernel(enable_backward=False)
def _tracks(q:wp.array2d(dtype=float), ticks:wp.array(dtype=int), active:wp.array(dtype=int),
            measured:wp.array4d(dtype=float), pieces:wp.array4d(dtype=float),
            last:wp.array3d(dtype=int), misses:wp.array3d(dtype=int)):
    w,side = wp.tid()
    now = ticks[w]
    for j in range(32):
        age = now - last[w,side,j]
        if last[w,side,j] < 0 or age > 400 or active[w] == 0:
            last[w,side,j] = -1
            pieces[w,side,j,4] = -1.0
        else:
            pieces[w,side,j,4] = float(age)*DT
    if active[w] == 0 or not _new_frame(now):
        return
    for lane in range(32):
        x = measured[w,side,lane,0]
        if x < 0.0:
            continue
        y = measured[w,side,lane,1]
        team = measured[w,side,lane,2]
        value = measured[w,side,lane,3]
        best = int(-1)
        empty = int(-1)
        cost = float(1.e8)
        second = float(1.e8)
        for j in range(32):
            seen = last[w,side,j]
            if seen < 0:
                if empty < 0:
                    empty = j
                continue
            if seen == now:
                continue
            distance = wp.length(wp.vec2(x-pieces[w,side,j,0],y-pieces[w,side,j,1]))
            prior_team = pieces[w,side,j,2]
            prior_value = pieces[w,side,j,3]
            if distance > 85.0 or (team>=0.0 and prior_team>=0.0 and team!=prior_team):
                continue
            if value>0.0 and prior_value>0.0 and value!=prior_value:
                distance += 38.25
            if distance < cost:
                second = cost
                cost = distance
                best = j
            elif distance < second:
                second = distance
        if best < 0:
            best = empty
            if best < 0:
                continue
            pieces[w,side,best,2] = -1.0
            pieces[w,side,best,3] = 0.0
        if team >= 0.0 or second-cost < 8.0:
            pieces[w,side,best,2] = team
        if value > 0.0 or second-cost < 8.0:
            pieces[w,side,best,3] = value
        pieces[w,side,best,0] = x
        pieces[w,side,best,1] = y
        pieces[w,side,best,4] = 0.0
        last[w,side,best] = now
        misses[w,side,best] = 0
    own = _car_mm(q,w,side)
    other = _car_mm(q,w,1-side)
    for j in range(32):
        seen = last[w,side,j]
        if seen >= 0 and seen < now:
            p = wp.vec2(pieces[w,side,j,0],pieces[w,side,j,1])
            if _fov(own,p) and not _blocked(own,p,other):
                misses[w,side,j] += 1
                if misses[w,side,j] >= 2:
                    last[w,side,j] = -1
                    pieces[w,side,j,4] = -1.0


@wp.kernel(enable_backward=False)
def _limit_command(cmd:wp.array2d(dtype=float),active:wp.array(dtype=int),health:wp.array(dtype=int)):
    w,side = wp.tid()
    k = side*2
    req = wp.vec2(cmd[w,k],cmd[w,k+1])
    if not wp.isfinite(req):
        wp.atomic_or(health,w,2)
        req = wp.vec2(0.0)
    req = req*wp.min(1.0,0.65/wp.max(wp.length(req),1.e-8))
    if active[w] == 0:
        req = wp.vec2(0.0)
    cmd[w,k] = req[0]
    cmd[w,k+1] = req[1]


@wp.kernel(enable_backward=False)
def _referee(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),cmd:wp.array2d(dtype=float),
             flags:wp.array(dtype=int),active:wp.array(dtype=int),stall:wp.array(dtype=int),
             stats:wp.array2d(dtype=int),ticks:wp.array(dtype=int),limit:int,
             initial:wp.array2d(dtype=float),health:wp.array(dtype=int)):
    w = wp.tid()
    if active[w] == 0:
        return
    for k in range(100):
        if not wp.isfinite(q[w,k]) or not wp.isfinite(v[w,k]):
            wp.atomic_or(health,w,4)
    if flags[w] != 0:
        active[w] = 0
        return
    moved = int(0)
    for i in range(32):
        k = 4+3*i
        pos = wp.vec2(q[w,k],q[w,k+1])
        start = wp.vec2(initial[w,k],initial[w,k+1])
        if wp.length(pos-start) > 0.1:
            moved += 1
    stats[w,1] = wp.max(stats[w,1],moved)
    if ticks[w] >= limit:
        active[w] = 0
        return
    touching = wp.abs(q[w,0]-q[w,2]) <= 0.302 and wp.abs(q[w,1]-q[w,3]) <= 0.302
    for side in range(2):
        k = side*2
        touching = (touching and wp.length(wp.vec2(v[w,k],v[w,k+1]))<0.008 and
                    wp.length(wp.vec2(cmd[w,k],cmd[w,k+1]))>0.05)
    if touching:
        stall[w] += 30
    else:
        stall[w] = 0
    if stall[w] >= 500:
        q[w,0] = 0.2
        q[w,1] = 1.8
        q[w,2] = 2.8
        q[w,3] = 0.2
        for k in range(4):
            v[w,k] = 0.0
        stall[w] = 0
        stats[w,0] += 1


@wp.kernel(enable_backward=False)
def _stop_at_end(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),ref:wp.array2d(dtype=float)):
    w,k = wp.tid()
    ref[w,k] = q[w,k]
    v[w,k] = 0.0


@wp.func
def _scoring(x:float,y:float,color:int):
    return (y>0.7335 and y<1.2665 and ((color==1 and x>0.0335 and x<0.3665) or
                                        (color==2 and x>2.6335 and x<2.9665)))


@wp.kernel(enable_backward=False)
def _settled(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),colors:wp.array2d(dtype=int),
             values:wp.array2d(dtype=int),stats:wp.array2d(dtype=int),ticks:wp.array(dtype=int),
             score:wp.array2d(dtype=int),speed:wp.array(dtype=float),final_q:wp.array2d(dtype=float),
             health:wp.array(dtype=int)):
    w = wp.tid()
    if stats[w,2] > 0:
        return
    max_speed = float(0.0)
    red = int(0)
    white = int(0)
    for i in range(32):
        k = 4+3*i
        if (not wp.isfinite(q[w,k]) or not wp.isfinite(q[w,k+1]) or
                not wp.isfinite(v[w,k]) or not wp.isfinite(v[w,k+1])):
            wp.atomic_or(health,w,4)
        max_speed = wp.max(max_speed,wp.length(wp.vec2(v[w,k],v[w,k+1])))
        color = colors[w,i]
        if _scoring(q[w,k],q[w,k+1],color):
            if color == 1:
                red += values[w,i]
            else:
                white += values[w,i]
    speed[w] = max_speed*1000.0
    if max_speed < 0.0005:
        stats[w,2] = ticks[w]
        score[w,0] = red
        score[w,1] = white
        for k in range(100):
            final_q[w,k] = q[w,k]


@wp.kernel(enable_backward=False)
def _gold_board(q:wp.array2d(dtype=float),event:wp.array2d(dtype=float),flags:wp.array(dtype=int),
                colors:wp.array2d(dtype=int),values:wp.array2d(dtype=int),score:wp.array2d(dtype=int),
                final_q:wp.array2d(dtype=float)):
    w = wp.tid()
    for k in range(100):
        if flags[w] != 0:
            final_q[w,k] = event[w,k]
        else:
            final_q[w,k] = q[w,k]
    red = int(0)
    white = int(0)
    for i in range(32):
        k = 4+3*i
        color = colors[w,i]
        if _scoring(final_q[w,k],final_q[w,k+1],color):
            if color == 1:
                red += values[w,i]
            else:
                white += values[w,i]
    score[w,0] = red
    score[w,1] = white


@wp.kernel(enable_backward=False)
def _finish(gold:int,flags:wp.array(dtype=int),stats:wp.array2d(dtype=int),
            score:wp.array2d(dtype=int),err:wp.array(dtype=int),peaks:wp.array(dtype=int),
            overflow:wp.array(dtype=int),allowed:int,total_capacity:int,
            winner:wp.array(dtype=int),valid:wp.array(dtype=int)):
    w = wp.tid()
    bits = err[w]
    if (overflow[w] & ~allowed) != 0 or peaks[0]>=total_capacity or peaks[1]>=NJ:
        bits = bits | 8
    result = int(-1)
    if gold == 1:
        if flags[w] == 1:
            result = 0
        if flags[w] == 2:
            result = 1
    else:
        if stats[w,2] == 0:
            bits = bits | 16
        if score[w,0] > score[w,1]:
            result = 0
        if score[w,1] > score[w,0]:
            result = 1
    err[w] = bits
    valid[w] = int(bits==0)
    if bits != 0:
        result = -1
    winner[w] = result


class DeviceArena:
    """One CUDA world per seed, 800 control cycles or 400 golden cycles per period.

    observe() returns masked local measurements. Only the experiment driver owns
    the physics and referee fields. The actions must be written to cmd on CUDA.
    """

    def __init__(self,seeds,golden=False):
        self.dev = wp.get_device("cuda:0")
        if not self.dev.is_cuda:
            raise RuntimeError("CUDA hardware is required")
        if isinstance(seeds,wp.array):
            if seeds.device != self.dev or seeds.dtype != wp.int32 or seeds.ndim != 1:
                raise ValueError("Expected one-dimensional CUDA int32 seeds on cuda:0")
            self.seeds = seeds
        else:
            self.seeds = wp.array(seeds,dtype=wp.int32,device=self.dev)
        self.n = self.seeds.shape[0]
        if self.n < 1:
            raise ValueError("The batch needs at least one world")
        self.golden = bool(golden)
        self.max_control_steps = 400 if self.golden else 800
        self._controls = 0
        self._observed = -1
        self._ended = False
        with wp.ScopedDevice(self.dev):
            self._build()

    def _build(self):
        n = self.n
        self.model = mujoco.MjModel.from_xml_string(field_mjcf())
        if (self.model.nq,self.model.nv,self.model.ngeom) != (NQ,NQ,38):
            raise RuntimeError("Unexpected two-car, 32-disk MJCF layout")
        self.sim = mjw.put_model(self.model)
        self.sim.opt.warn_overflow &= ~(mjw.OverflowType.ITERATIONS|mjw.OverflowType.LS_ITERATIONS)
        self._iteration_flags = int(mjw.OverflowType.ITERATIONS|mjw.OverflowType.LS_ITERATIONS)
        self.q0 = wp.zeros((n,NQ),dtype=float)
        self._colors = wp.empty((n,DISKS),dtype=int)
        self._values = wp.empty((n,DISKS),dtype=int)
        self.health = wp.zeros(n,dtype=int)
        wp.launch(_layout,n,[self.seeds,self.q0,self._colors,self._values,self.health],device=self.dev)
        self.stall = wp.zeros(n,dtype=int)
        self.stats = wp.zeros((n,3),dtype=int)
        self.ticks = wp.zeros(n,dtype=int)
        self.active = wp.full(n,1,dtype=int)
        self._gold = wp.full(n,int(self.golden),dtype=int)
        self._stop = wp.zeros(n,dtype=int)
        self._ref = wp.zeros((n,4),dtype=float)
        self.cmd = wp.zeros((n,4),dtype=float)
        self.flags = wp.zeros(n,dtype=int)
        self.event_time = wp.zeros(n,dtype=float)
        self._event_q = wp.zeros((n,NQ),dtype=float)
        self._event_v = wp.zeros((n,NQ),dtype=float)
        self.peaks = wp.zeros(3,dtype=int)
        self.score = wp.zeros((n,2),dtype=int)
        self.settled_q = wp.zeros((n,NQ),dtype=float)
        self.winner = wp.full(n,-1,dtype=int)
        self.valid = wp.zeros(n,dtype=int)
        self.last_speed = wp.zeros(n,dtype=float)
        self.cars = wp.full((n,2,4),-1.,dtype=float)
        self.pieces = wp.full((n,2,TRACKS,5),-1.,dtype=float)
        self._detect = wp.empty((n,2,DISKS,4),dtype=float)
        self._last = wp.full((n,2,TRACKS),-1,dtype=int)
        self._misses = wp.zeros((n,2,TRACKS),dtype=int)
        self.data = self._new_data()
        # Capture even the first solver invocation: Warp's eager capture_while
        # reads its loop predicate on the host when called outside CUDA capture.
        with wp.ScopedCapture(device=self.dev) as capture:
            self._physics()
        self._graph = capture.graph

    def _new_data(self):
        data = mjw.make_data(self.model,nworld=self.n,nconmax=NCON,njmax=NJ)
        wp.copy(data.qpos,self.q0)
        return data

    def _physics(self):
        d = self.data
        launch = wp.launch
        launch(_drive,(self.n,34),[d.qvel,d.qfrc_applied,self.cmd,self._stop],device=self.dev)
        mjw.step(self.sim,d)
        launch(_pin_cars,(self.n,4),[d.qpos,d.qvel,self._stop,self._ref],device=self.dev)
        launch(_goals,self.n,[d.qpos,d.qvel,self._colors,self._gold,self.flags,self.ticks,
                              self.event_time,self._event_q,self._event_v],device=self.dev)
        launch(_peak_all_steps,self.n,[d.nacon,d.nefc,d.overflow,self.peaks],device=self.dev)

    def observe(self):
        if self._ended:
            raise RuntimeError("The period has ended")
        if self._observed == self._controls:
            return self.cars,self.pieces
        q = self.data.qpos
        dims = (self.n,2)
        wp.launch(_navigation,dims,[q,self.seeds,self.ticks,self.active,self.cars],device=self.dev)
        wp.launch(_detections,(self.n,2,DISKS),[q,self._colors,self._values,self.seeds,self.ticks,
                  self.active,self.cars,self._detect],device=self.dev)
        wp.launch(_tracks,dims,[q,self.ticks,self.active,self._detect,self.pieces,self._last,
                                self._misses],device=self.dev)
        self._observed = self._controls
        return self.cars,self.pieces

    def step(self):
        if self._ended or self._controls >= self.max_control_steps:
            raise RuntimeError("The scheduled control period has ended")
        wp.launch(_limit_command,(self.n,2),[self.cmd,self.active,self.health],device=self.dev)
        for _ in range(SUBSTEPS):
            wp.capture_launch(self._graph)
        d = self.data
        wp.launch(_referee,self.n,[d.qpos,d.qvel,self.cmd,self.flags,self.active,self.stall,
                  self.stats,self.ticks,self.max_control_steps*SUBSTEPS,self.q0,self.health],device=self.dev)
        self._controls += 1

    def finish(self):
        if self._controls != self.max_control_steps:
            raise RuntimeError("Complete all control cycles before scoring")
        if not self._ended:
            d = self.data
            if not self.golden:
                self._stop.fill_(1)
                self.cmd.zero_()
                wp.launch(_stop_at_end,(self.n,4),[d.qpos,d.qvel,self._ref],device=self.dev)
                # Independent first stable sample per world, checked at 25 ms intervals.
                # Fixed host schedule requires no intermediate readback of the boards.
                for _ in range(120):
                    for _ in range(5):
                        wp.capture_launch(self._graph)
                    wp.launch(_settled,self.n,[d.qpos,d.qvel,self._colors,self._values,self.stats,
                              self.ticks,self.score,self.last_speed,self.settled_q,self.health],device=self.dev)
            else:
                wp.launch(_gold_board,self.n,[d.qpos,self._event_q,self.flags,self._colors,self._values,
                          self.score,self.settled_q],device=self.dev)
            wp.launch(_finish,self.n,[int(self.golden),self.flags,self.stats,self.score,self.health,
                      self.peaks,d.overflow,self._iteration_flags,self.n*NCON,self.winner,self.valid],
                      device=self.dev)
            self._ended = True
        return dict(score=self.score,winner=self.winner,gold_mask=self.flags,gold_time=self.event_time,
                    stats=self.stats,valid=self.valid,health=self.health,peaks=self.peaks,
                    settled_max_speed_mm_s=self.last_speed,overflow=self.data.overflow,
                    settled_q=self.settled_q,disc_colors=self._colors,disc_values=self._values)
