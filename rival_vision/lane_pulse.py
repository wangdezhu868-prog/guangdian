"""Counterfactual one-tick restart. Identical prefix, then stop; no action is sent."""
from argparse import ArgumentParser
from copy import deepcopy
from math import cos, sin, radians, sqrt, dist
from pathlib import Path
from statistics import median

from . import lane_scan as data, phase_loop as lab
from .lane_open import check, STEP, TARGET

p = lab.p
c = p.c
ZERO = dict(action="stop",vx_m_s=0.,vy_m_s=0.)
OUT = data.OUT.with_name("pulse.json")
ANGLES = (0.,2.5,5.,7.5)
ARMS = ("hold","native","scout","slow")
HORIZON = 2550
METRICS = ("advance_mm","side_mm","closer_mm","settle_ms")
VARIANTS = ("inner","inner_twice","parked_twice","retreated")
LATE = tuple(origin+"_"+str(a) for origin in ("image","decision") for a in ANGLES)


def variant_choices(z):
    samples = z["samples"] if "trace" in z else z["moving_samples"]
    sequence = list(data.lane.observations(z))
    candidates = data.options(sequence,[])
    chosen = {name:candidates[name] for name in VARIANTS if name in candidates}
    last = None
    for v in sequence:
        if not v["still"] or not v["inner"]["outward"]:
            continue
        if last and last["now"]+STEP==v["now"] and last["anchor_ms"]==v["anchor_ms"]:
            if last["stationary"] and v["stationary"]:
                chosen.setdefault("parked_twice",v)
            # On this arm, require the last full window to be stationary and
            # two positive windows. Verify actual retreat in the applied prefix.
            history = samples[v["received_ms"]//STEP:v["now"]//STEP]
            if v["stationary"] and any(s["motion"]["guard"]["action"]=="room" and
                    history[-1]["motion"]["end_mm"][0]<s["motion"]["odom_mm"][0] for s in history):
                chosen.setdefault("retreated",v)
        last = v
    return chosen


def scout_command(car,target):
    """Reuse the original locked-heading scout controller from cross_guard.candidate."""
    check(target==TARGET and car[0]<target[0] and abs(car[1]-target[1])<target[0]-car[0],
          "different scout segment")
    scout = p.guard.route.SkillLibraryCPU(0)
    scout.exec_skill,scout.exec_phase,scout.exec_pphase = 8,0,5
    scout.exec_route[:] = target
    scout.exec_meta[1] = 1.
    x,y = (round(float(u),5) for u in scout.execute(car,[-1.,-1.,0.,0.,99.],0.,8,False))
    return dict(action="active_recon_raid",vx_m_s=x,vy_m_s=y)


def timing(info):
    mode = info["mode"]
    return ("mcu" if mode=="flip" else mode if mode in lab.gate.WIRE else "stock",
            lab.CLOCKS[info["clock"]][1])


def prefix(info,samples):
    """Recreate odometry, heartbeat, sampled commands and GMR state exactly."""
    n = len(samples)+HORIZON//STEP
    bot = p.Vehicle([dict(policy_use=None)]*n,[dict(state=None,detections=[])]*n,"native",info["grip"])
    with lab.wire(*timing(info)):
        for i,s in enumerate(samples):
            ref = s["motion"]
            motion,_ = bot.advance(ref["applied"],i)
            for k in ("odom_mm","initial_m_s","wire_body","sampled_body","field_targets_mm_s","end_mm"):
                check(motion[k]==ref[k],"divergent prefix "+k)
    return bot


def pulse(bot,info,index,cmd):
    """Run the actual adapter once then demand zero for the rest of the horizon."""
    car = deepcopy(bot)
    with lab.wire(*timing(info)):
        for i in range(HORIZON//STEP):
            car.advance(cmd if i==0 else ZERO,index+i)
    points = car.history[index*30:]
    speeds = car.speeds[index*30:]
    check(len(points)==1+HORIZON//5 and speeds[-1]<.005,"not stopped")
    settled = 5*(1+max((j for j,v in enumerate(speeds) if v>=.005),default=-1))
    start,end = points[0],points[-1]
    return points,dict(request=cmd,advance_mm=round(end[0]-start[0],3),
                       side_mm=round(end[1]-start[1],3),settle_ms=settled,
                       closer_mm=round(dist(start,TARGET)-dist(end,TARGET),3),
                       tail_mm=round(dist(points[STEP//5],end),3))


def path(dx,t,tau=None,degree=0.):
    """Extend quality_stress.angled to a late turn from any point on 'continue'."""
    # By 1.36 s the straight pass is at rest. This remains true beyond the old horizon.
    if tau is None or t<=tau:
        return c.path("continue",dx,min(t,1.5))
    x,y = c.path("continue",dx,tau)
    v = c.transverse_speed("continue",tau)
    a = radians(degree)
    u = t-tau
    r = min(u,(v*cos(a)+sqrt(c.SPEED**2-(v*sin(a))**2))/c.ACCEL)
    delta = c.ACCEL*r*(u-.5*r)
    return [x-delta*sin(a),y+v*u-delta*cos(a)]


def scenarios(info,cue):
    """Labels and future paths only enter the judge after all commands have been chosen."""
    if info["arm"]=="return":
        return [("observed",c.TURN,5.)]
    check(info["arm"]=="continue","positive in empty fixture")
    # 'image' shares every observation consumed by this observer through
    # its latest main exposure. 'decision' shares the entire prefix.
    return [("observed",None,0.)]+[(key+"_"+str(a),cue[stamp]*.001,a)
            for key,stamp in (("image","t_ms"),("decision","now")) for a in ANGLES]


def score(points,dx,now,tau,angle):
    """Stop on far-side exit, contact or horizon. Times are upper bounds on a 5 ms mesh."""
    pad = contact = None
    prev = None
    for j,xy in enumerate(points):
        t = (now+5*j)*.001
        x,y = path(dx,t,tau,angle)
        rel = x-xy[0],y-xy[1]
        if prev is None:
            prev = rel
        if pad is None and p.guard.geo.crosses(prev,rel,328.):
            pad = 5*j
        if p.guard.geo.crosses(prev,rel,294.):
            contact = 5*j
            break
        if tau is not None and rel[1]<-328.:
            break
        prev = rel
    check(tau is None or contact is not None or rel[1]<-328.,"incomplete crossing")
    return dict(pad_ms=pad,contact_ms=contact,end_ms=5*j)


def experiment(info,z,cue):
    index = cue["now"]//STEP
    sample = z["samples"] if "trace" in z else z["moving_samples"]
    rows = z.get("trace",z)["rows"]
    bot = prefix(info,sample[:index])
    car = rows[index]["policy_execution"]["route_input"]["car_v2"]
    check(dist(car[:2],bot.xy)<.01,"motion and decision disagree")
    direct = scout_command(car,cue["target"])
    ratio = .05/(abs(direct["vx_m_s"])+abs(direct["vy_m_s"]))
    slow = dict(direct,**{k:round(direct[k]*ratio,5) for k in ("vx_m_s","vy_m_s")})
    trial = {"hold":ZERO,"native":sample[index]["cmd"],"scout":direct,"slow":slow}
    motion = {k:pulse(bot,info,index,v) for k,v in trial.items()}
    result = {}
    for k,(points,r) in motion.items():
        judge = {key:score(points,info["dx"],cue["now"],tau,a)
                 for key,tau,a in scenarios(info,cue)}
        result[k] = dict(free_motion=r,judge=judge)
    return dict(info=info,cue=cue,origin_mm=bot.xy,arms=result)


def summarize(rows):
    arms = {}
    common = [row for row in rows if all(a["judge"]["observed"]["contact_ms"] is None
                                          for a in row["arms"].values())]
    for mode in ARMS:
        all_rows = [row["arms"][mode] for row in rows]
        observations = [r["arms"][mode]["free_motion"] for r in common]
        stats = {}
        for name in (*METRICS,"tail_mm"):
            values = [r[name] for r in observations]
            stats[name] = [min(values),median(values),max(values)] if values else []
        stress = {}
        for key in ("observed",*LATE):
            pairs = [(r["arms"]["hold"]["judge"][key],r["arms"][mode]["judge"][key])
                     for r in rows if key in r["arms"]["hold"]["judge"]]
            vals = [b for a,b in pairs]
            stress[key] = dict(n=len(vals),pad=sum(v["pad_ms"] is not None for v in vals),
                               added=sum(a["contact_ms"] is None and b["contact_ms"] is not None for a,b in pairs),
                               saved=sum(a["contact_ms"] is not None and b["contact_ms"] is None for a,b in pairs),
                               added_pad=sum(a["pad_ms"] is None and b["pad_ms"] is not None for a,b in pairs),
                               contact=sum(v["contact_ms"] is not None for v in vals))
        arms[mode] = dict(metrics=stats,stress=stress)
    return dict(n=len(rows),joint_no_contact=len(common),arms=arms)


def study(smoke=False):
    cases = {}
    cohorts = {name:[] for name in VARIANTS}
    for key,info,z in data.corpus():
        if smoke and key not in ("phase/8130000_415_continue_watch_fixed_nominal_host",
                                 "edge/brake_8130000_415_return_watch_fixed"):
            continue
        for name,cue in variant_choices(z).items():
            ref = key+"@"+str(cue["now"])
            if ref not in cases:
                cases[ref] = experiment(info,z,cue)
            cohorts[name].append(ref)
    summary = {name:{arm:summarize([cases[k] for k in keys if cases[k]["info"]["arm"]==arm])
                     for arm in c.ARMS} for name,keys in cohorts.items()}
    scripts = [__file__,data.__file__,data.lane.__file__,lab.__file__,p.__file__,p.guard.__file__,
               p.guard.route.__file__,p.d.mc.__file__,p.d.mc.hb.__file__,p.guard.grip.__file__,
               Path(lab.__file__).with_name("phase_wire.py"),c.__file__]
    return dict(scripts={Path(f).name:data.digest(f) for f in scripts},
                inputs={path:data.digest(data.ROOT/path) for path,n in data.MANIFESTS.values()},
                cases=cases,cohorts=cohorts,summary=summary,sent_frames=0)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--inspect",action="store_true")
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    report = study(args.smoke)
    for name,bins in report["summary"].items():
        print(name,[(arm,v["n"]) for arm,v in bins.items()])
        for k,r in bins["continue"]["arms"].items():
            print(k,[r["metrics"][f] for f in METRICS],[(a["pad"],a["contact"]) for a in r["stress"].values()])
    if not args.smoke and not args.inspect:
        data.verify(report,args.out,args.save)
