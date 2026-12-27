"""Synthetic event clock for real EdgeShadow callbacks with measured-age gating.

The sole vehicle-to-camera link is own pose. The sole camera-to-vehicle link is
committed observer data. All packet transformations are offline simulations.
"""
from contextlib import contextmanager, nullcontext, ExitStack
from copy import deepcopy
from hashlib import sha256
import heapq

from hardware_v3.stop.log import check
from . import edge_loop as edge, edge_flip, phase_gate as gate
from .edge_shadow import EdgeShadow
from .paired_fix import fingerprint

p, m, q = edge.p, edge.p.m, edge.q
MS, BEGIN = m.MS, m.BEGIN
# Primary exposure offset, additional output delay from decision 2 onwards.
CLOCKS = {"nominal": (50,0), "dispatch": (50,60), "edge_late": (60,0),
          "prior10": (10,0), "pair_late": (70,0), "prior20": (20,0),
          "early": (30,0), "both": (30,60)}
TICKS = p.c.TICKS


def when(ms):
    return BEGIN+ms*MS


def agenda(phase, ticks=TICKS):
    """Order at a tie: pose and copy, inference completion, side, poll, worker start."""
    check(phase in (10,20,30,50,60,70) and 2 <= ticks <= TICKS, "unsupported schedule")
    events, poses = [], set()
    for i in range(ticks):
        t = i*150
        poses.add(t)
        events.append((t,4,"poll",i))
        if i == ticks-1:
            continue
        # Main takes 75 ms after copying, each following front probe 20/15 ms.
        for shift, begin, done in ((0,10,85),(50,85,105),(100,110,125)):
            if shift and i == ticks-2:
                continue
            sensor = t+phase+shift
            poses.add(sensor)
            events.extend(((sensor+10,1,"copy",sensor),
                           (t+phase+begin,5,"work",sensor),
                           (t+phase+done+7,3,"side",sensor)))
    events.extend((t,0,"pose",t) for t in poses)
    return sorted(events)


@contextmanager
def wire(mode, delay):
    from .phase_wire import transform
    mc = p.d.mc
    original = mc.heartbeat_audit
    def send(rows, *args, **kwargs):
        changed = [dict(r, preview_ns=r["decision_ns"]+(delay*MS if j>=2 else 0))
                   for j,r in enumerate(rows)]
        report = original(changed, *args, **kwargs)
        return dict(report, trace=transform(report["trace"],mode))
    reset = edge_flip.reset_sample() if mode == "mcu" else nullcontext()
    with m.override(mc,"heartbeat_audit",send), reset:
        yield


class End(Exception):
    pass


@contextmanager
def identical_pixels(live, net, memo):
    """Reuse only stateless outputs for byte-identical model inputs in one run.

    Keep all tracker, geometry, control and pose computations live. The near
    decoder stamps the exposure and view after running its image-only network.
    """
    if memo is None:
        yield
        return
    def bind(fn, name):
        def reuse(im, *extra):
            key = name, im.shape, im.dtype.str, sha256(im.tobytes()).digest()
            if key not in memo:
                if len(memo)>=4096:
                    memo.clear()
                memo[key] = deepcopy(fn(im,*extra))
            result = deepcopy(memo[key])
            if name=="center":
                for det in result:
                    det.update(camera=extra[0],time_s=float(extra[1]))
            return result
        return reuse
    with ExitStack() as scope:
        for model,attr,name in ((live.stack.detector.base,"detect","center"),
                                (net,"detect","side"),(live.stack.chess,"boxes","chess")):
            scope.enter_context(m.override(model,attr,bind(getattr(model,attr),name)))
        yield


def record(root, net, k, clock, mode, memo=None):
    seed,dx,rival,arm,grip = k
    phase,delay = CLOCKS[clock]
    world = p.Fixture(seed,dx,rival)
    now = [BEGIN]
    live = EdgeShadow(*world.rig, root, team="red", golden=True, timed_gold=True,
                      trace_plan=True, pair_offset_ms=phase, visible=net, run_id="phase",
                      synthetic_clock=lambda: now[0])
    bot = live.car.sprint
    check(arm=="watch" and bot.opponent_source=="camera"
          and bot.onnx_single.sess.get_providers()==["CPUExecutionProvider"]
          and live.stack.detector.threshold==p.THRESHOLD, "wrong pipeline")
    bot.skills = m.PushSkillLibraryCPU(0)
    requests, samples, pairs, packets = [], [], [], {}
    car = p.Vehicle(live.rows, pairs, arm, grip)
    surveyed = mode in gate.WIRE
    car.brake = gate.Decision(mode,packets,surveyed=surveyed)
    queue = agenda(phase)
    boundary = [TICKS*150,"horizon"]
    active = [None]
    tick, infer, detect = live.trace.tick, live.stack.infer, live.stack.detector.detect
    def capture(*a,**kw):
        cmd = tick(*a,**kw)
        requests.append({name:cmd[name] for name in ("action","vx_m_s","vy_m_s")})
        return cmd

    def paired(*a,**kw):
        batch = infer(*a,**kw)
        ts = active[0]
        packet = packets[ts]
        check(packet["pair"] and batch and round(batch[1]["time_s"]*1000)==ts,"different pair")
        drain(packet["ready"],2)
        packet.update(views=sorted(batch[1]["views"]),
                      pieces=[[float(v["x"]),float(v["y"])] for v in batch[1]["pieces"]],
                      rear=any(d["camera"]=="rear" for d in batch[2]))
        return batch

    def detected(im,camera,t):
        rows = detect(im,camera,t)
        ts = active[0]
        check(ts==round(t*1000),"detector order")
        packet = packets[ts]
        packet[camera+"_pred"] = fingerprint(rows)
        packet[camera+"_rows"] = rows
        if not packet["pair"]:
            check(camera=="front","probe used rear")
            drain(packet["ready"],2)
        return rows

    def command(i):
        check(live.poll() and len(requests)==i+1,"decision missed")
        row = live.rows[i]
        item = gate.packet_at(packets,row["observation"],150*i)
        if i:
            pairs.append(dict(state=None,detections=([dict(camera="rear")] if item and item["rear"] else [])))
        cmd = requests[-1]
        motion, positions = car.advance(cmd,i)
        for j,point in enumerate(positions,1):
            reason = world.boundary(point,(150*i+10*j)/1000)
            if reason:
                boundary[:] = [150*i+10*(j-1), reason]
                break
        samples.append(dict(cmd=cmd, motion=motion))

    def step(t,kind,value):
        check(when(t)>=now[0], "clock reversal")
        now[0] = when(t)
        if kind=="poll":
            command(value)
        elif kind=="pose":
            check(t%5==0 and t//5<len(car.history) and
                  live.pose(when(t), *car.history[t//5], 0.), "unavailable odometry")
        elif kind=="copy":
            ts = value
            slot = (ts-phase)%150
            xy = car.history[ts//5]
            frames = world.frames(xy,ts/1000)
            check(ts not in packets, "duplicate exposure")
            packet = packets[ts] = dict(ms=ts, pair=slot==0, pose=xy,
                ready=ts+{0:85,50:55,100:25}[slot])
            for name in ("front","rear"):
                im = frames[name]
                packet[name+"_hash"] = sha256(im.tobytes()).hexdigest()
                event = dict(camera=name,sensor_ns=when(ts),received_ns=when(ts+5),copied_ns=now[0])
                ok = live.image(event,live.profiles[name],im)
                check(ok==(name=="front" or slot==0),"misrouted frame")
        elif kind=="work":
            check(active[0] is None,"overlapping producers")
            active[0] = value
            check(live.process() and now[0]==when(packets[value]["ready"]),"missed completion")
            active[0] = None
        elif kind=="side":
            packet = packets[value]
            check(live.side_step() and live.side_events, "no side result")
            event = live.side_events[-1]
            check(event["sensor_ns"]==when(value) and event["paired"]==packet["pair"]
                  and event["done_ns"]==when(t) and t==packet["ready"]+7, "side mismatch")
            packet.update(event={a:event[a] for a in ("proposal","edge","lk")},side_ready=t)
        else:
            raise ValueError(kind)

    def drain(until,priority):
        while queue and queue[0][:2] < (until,priority):
            time,_,kind,value = heapq.heappop(queue)
            if time>boundary[0]:
                raise End
            step(time,kind,value)
        if until>boundary[0]:
            raise End
        check(when(until)>=now[0], "work overrun")
        now[0] = when(until)

    def drive():
        live.begin()
        try:
            drain(150*TICKS,6)
        except End:
            check(boundary[1]!="horizon","unexpected cutoff")
        now[0] = when(boundary[0])
        return live.finish()

    with (identical_pixels(live,net,memo),
          m.override(live.trace,"tick",capture), m.override(live.stack,"infer",paired),
          m.override(live.stack.detector,"detect",detected),
          wire(mode if surveyed else "stock",delay)):
        trace = m.commit_trace.record(live.car,drive)
    check(trace["sent_frames"]==0 and len(samples)==len(trace["rows"])-1,"observer leak")
    return dict(key=list(k),clock=clock,mode=mode,surveyed=surveyed,end_ms=boundary[0],
                reason=boundary[1],samples=samples,packets=list(packets.values()),trace=trace)
