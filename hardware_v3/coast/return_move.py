"""One temporary lateral waypoint during return, coupled MuJoCo replay only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from . import return_reach as ref, incoming_track as track, incoming_choice as obs

sw,d,c,sim = ref.sw,ref.d,ref.c,ref.sim
check = ref.require
ROOT = Path(__file__).resolve().parent
OUT = ROOT/"return_move.json"
# Capture interval, processing budget, observations required, alternating error.
DESIGN = {"hold": (150,85,0,0), "one150": (150,85,1,0), "two150": (150,85,2,0),
          "one50": (50,85,1,0), "two50": (50,85,2,0),
          "one25lag": (50,25,1,0), "two25lag": (50,25,2,0),
          "a15": (50,85,1,15), "b15": (50,85,1,-15)}
FACES = ("fixed","release")


def choose(frames,now,count,error):
    """Single frame gives side only. Two must resolve an approaching disk."""
    check(count in (0,1,2) and isfinite(error) and error>=0,"bad observation specification")
    if not count:
        return None
    ready = [f for f in frames if f.ready_ms<=now][-count:]
    if len(ready)<count:
        return None
    last = ready[-1]
    if (not all(x.capture_ms<=x.ready_ms and isfinite(x.x) and isfinite(x.y) for x in ready)
        or now-last.capture_ms>150 or last.x-error<=obs.FRONT or abs(last.y-1000.)<=error):
        return None
    if count==2 and obs.select(ready,now,error) not in ("in","out"):
        return None
    return dict(ms=now,side=1 if last.y>1000. else -1,frames=[vars(f) for f in ready])


class Camera:
    """Synthetic, ideal association. Only an observed centre enters the controller."""
    def __init__(self,design):
        self.interval,self.lag,self.count,self.error = DESIGN[design]
        self.fixes = []
        self.event = None

    def capture(self,ms,x,y):
        if self.event is not None or ms<50 or (ms-50)%self.interval:
            return
        if not (0.<x<=1100. and 0.<y<2000.):  # parked disks are outside this synthetic strip
            return
        noise = self.error*(-1 if len(self.fixes)%2 else 1)
        self.fixes.append(obs.Fix(ms,ms+self.lag,x+noise,y+noise))

    def aim(self,ms):
        if self.event is None:
            self.event = choose(self.fixes,ms,self.count,abs(self.error))
        return self.event


def experiment(model,case,arm,control,due,design):
    """Run unmodified station_wait with a local camera tap and one waypoint substitution."""
    check(arm in FACES and design in DESIGN,"unknown intervention")
    camera = Camera(design)
    origin = 0 if arm=="fixed" else sim.SETUP_MS
    loop = track.TrackingLoop(origin,None,0)
    class Motion(d.Return):
        def follow(self,world,k):
            camera.capture(origin+k*ref.STEP,float(world.qpos[7])*1000.,float(world.qpos[8])*1000.)
            return super().follow(world,k)

    class Station(sw.probe.st.StationLoop):
        def command(self,skills,position,velocity,target,now,budget):
            # Return.follow calls us only after it has switched out of pushing.
            ms = round(now*1000.)
            if ms>=self.wait:
                event = camera.aim(origin+ms)
                if event:
                    if self.resume_ms is None:
                        self.resume_ms = ms
                    loop.cue,loop.side = event["ms"],event["side"]
                    return loop.command(skills,position,velocity,self.station,now,budget)
            return super().command(skills,position,velocity,target,now,budget)

    # Scoped to this offline, single-threaded simulator. No global deployment hook.
    with patch.object(d,"Return",Motion),patch.object(sw.probe.st,"StationLoop",Station):
        result = sw.run(model,case,None if arm=="fixed" else 0,control,due)
    if camera.event:
        ev = camera.event
        check(loop.first==ev["ms"] and loop.first>=result["resume_ms"] and
              all(f["capture_ms"]>=result["spawn_ms"] and f["ready_ms"]<=loop.first
                  for f in ev["frames"]),"decision before exposure, delivery or permission")
    return result,camera.event


def metrics(result,event):
    hit = min((times[0] for times in result["hits_ms"].values() if times),default=None)
    return dict(cue=event,first_contact_ms=hit,clean=result["clean"],primary=result["primary"],
                own=result["own"]["status"],incoming=result["incoming"]["status"],
                recovered=result["usable_ms"] is not None,car_final_mm=result["car_final_mm"])


def tally(rows,arm,design):
    pairs = [(r[arm]["hold"],r[arm][design]) for r in rows]
    counts = ref.clock.contrasts([(a["clean"],b["clean"]) for a,b in pairs])
    return dict(n=len(pairs),baseline=counts.pop("fixed"),trial=counts.pop("release"),**counts,
                triggered=sum(b["cue"] is not None for _,b in pairs),
                before_contact=sum(b["cue"] is not None and (b["first_contact_ms"] is None or
                    b["cue"]["ms"]<b["first_contact_ms"]) for _,b in pairs),
                own_retained=sum(b["own"]=="rested_in" for _,b in pairs),
                unresolved=sum("unresolved" in (b["own"],b["incoming"]) for _,b in pairs),
                back_by_end=sum(b["recovered"] for _,b in pairs))


def study(smoke=False):
    archive = (ROOT/"station_wait.json").read_bytes()
    data = json.loads(archive)
    raw = (ROOT/"station_probe.json").read_bytes()
    controls = json.loads(raw)
    check(sha256(raw).hexdigest()==data["source_sha256"] and sim.mj.__version__==data["mujoco"],
          "changed physics or input")
    ref.clock.validate(data,controls)
    sources = {ref.key(r):r for r in controls["controls"]}
    model = sim.field()
    rows = []
    for row in data["rows"]:
        if smoke and (row["case"]!="center" or row["lane"]!="out_top" or row["start_sign"]!=1):
            continue
        line = {key:row[key] for key in (*ref.clock.FIELDS,"due_ms")}
        for arm in FACES:
            line[arm] = {}
            for design in DESIGN:
                r,event = experiment(model,row["case"],arm,sources[ref.key(row)],row["due_ms"],design)
                baseline = ref.arm_data(row,arm)
                if not event:
                    check(baseline==r,"motion changed without a decision")
                else:
                    check(baseline["car_at_spawn_mm"]==r["car_at_spawn_mm"],"changed before appearance")
                    for k,hits in baseline["hits_ms"].items():
                        before = lambda ts:[t for t in ts if t<event["ms"]]
                        check(before(hits)==before(r["hits_ms"][k]),"premature contact change")
                line[arm][design] = metrics(r,event)
        rows.append(line)
    check(len(rows)==(4 if smoke else 96),"incomplete comparison")
    groups = {"all":rows}
    for due in ref.clock.DUE:
        for lane in ("in","out"):
            groups[lane+"_"+str(due)] = [r for r in rows if r["lane"].startswith(lane+"_") and r["due_ms"]==due]
    summary = {g:{a:{mode:tally(rs,a,mode) for mode in DESIGN} for a in FACES} for g,rs in groups.items()}
    return dict(station_wait_sha256=sha256(archive).hexdigest(),mujoco=sim.mj.__version__,
                assumptions="Perfect single incoming association. No driver. No opponent robot.",
                clocks={k:list(v) for k,v in DESIGN.items()},duration_ms=track.HOLD_MS,
                shift_mm=track.SHIFT_MM,summary=summary,rows=rows)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--smoke",action="store_true")
    group.add_argument("--save",action="store_true")
    args = cli.parse_args()
    result = study(args.smoke)
    if args.save:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    if not args.smoke:
        check(json.loads(args.out.read_bytes())==result,"trajectory result drift")
    for arm,arms in result["summary"]["all"].items():
        for mode,r in arms.items():
            print(arm,mode,r["trial"],"gains",r["gained"],"losses",r["lost"],
                  "own",r["own_retained"],"pending",r["unresolved"],"recovered",r["back_by_end"])
