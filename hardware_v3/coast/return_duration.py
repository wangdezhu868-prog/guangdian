"""Bound a one-sided waypoint. Freeze duration before checking changed disk paths."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from unittest.mock import patch

from . import return_move as move

ref,probe = move.ref,move.sw.probe
check = ref.require
OUT = move.ROOT/"return_duration.json"
LENGTHS = (80,160,240,320,400,600)
POLICY = "one50"


def replay(model,source,arm,due,ms,*,opposite=False):
    """Invert the observation at exposure for a diagnostic wrong-target control."""
    original = move.Camera.capture
    def flipped(cam,now,x,y):
        original(cam,now,x,2000.-y)
    control = patch.object(move.Camera,"capture",flipped) if opposite else nullcontext()
    with control,patch.object(move.track,"HOLD_MS",ms or 600):
        trial,event = move.experiment(model,source["case"],arm,source,due,POLICY if ms else "hold")
    return move.metrics(trial,event)


def paired(records,arm,mode):
    report = move.tally(records,arm,mode)
    report["both"] = sum(r[arm][mode]["clean"] and r[arm][mode]["recovered"] for r in records)
    return report


def choose(stats):
    """Common duration. Keep the original disk, all returns and earlier saves in BOTH arms."""
    def rank(ms):
        entries = [s[str(ms)] for s in stats.values()]
        if not all(q["own_retained"]==q["back_by_end"]==q["n"] and q["lost"]==q["unresolved"]==0
                   for q in entries):
            return (-1,-ms)
        return (sum(q["gained"] for q in entries),-ms)
    return max((0,*LENGTHS),key=rank)


def shifted(lane,begin,end):
    """Withhold a larger launch offset and a smaller terminal perturbation."""
    y0,y1 = move.d.geo.LANES[lane]
    side = 1 if y0>0 else -1
    line = y0+(y1-y0)*(probe.STOP-1000.)/(move.d.geo.GATE-1000.)
    return (y0+1.2*side*begin*move.d.geo.RADIUS,
            line+.5*side*end*move.d.geo.RADIUS/4.)


def study():
    raw = move.OUT.read_bytes()
    parent = json.loads(raw)
    check(parent["mujoco"]==move.sim.mj.__version__ and parent["duration_ms"]==600
          and parent["clocks"][POLICY]==[50,85,1,0] and len(parent["rows"])==96,
          "changed parent")
    archive = (move.ROOT/"station_wait.json").read_bytes()
    inputs = (move.ROOT/"station_probe.json").read_bytes()
    check(parent["station_wait_sha256"]==sha256(archive).hexdigest() and
          json.loads(archive)["source_sha256"]==sha256(inputs).hexdigest(),"input drift")
    controls = {ref.key(r):r for r in json.loads(inputs)["controls"]}
    model = move.sim.field()
    records = []
    for p in parent["rows"]:
        source = controls[ref.key(p)]
        record = {k:p[k] for k in (*ref.clock.FIELDS,"due_ms")}
        for arm in move.FACES:
            baseline,default = p[arm]["hold"],p[arm][POLICY]
            items = {"hold":baseline,"0":baseline,"600":default}
            for ms in LENGTHS[:-1]:
                item = replay(model,source,arm,p["due_ms"],ms)
                check(default["cue"]==item["cue"],"duration changed the trigger")
                items[str(ms)] = item
            record[arm] = items
        records.append(record)
    stats = {arm:{str(ms):paired(records,arm,str(ms)) for ms in (0,*LENGTHS)} for arm in move.FACES}
    selected = choose(stats)
    print("duration locked",selected,flush=True)
    # No evaluation of the altered conditions until the duration has been selected.
    new = {}
    with patch.object(probe,"path",shifted):
        for k in controls:
            control = probe.control(model,*k)
            check(control["final_margin_mm"]>0 and control["entered"],"changed empty lane score")
            new[k] = control
    held = []
    for r in records:
        source = new[ref.key(r)]
        row = {k:r[k] for k in (*ref.clock.FIELDS,"due_ms")}
        for arm in move.FACES:
            rows = {"hold":replay(model,source,arm,r["due_ms"],0)}
            for mode in ("selected","opposite"):
                rows[mode] = replay(model,source,arm,r["due_ms"],selected,opposite=mode=="opposite")
            row[arm] = rows
        held.append(row)
    summary = {arm:{name:paired(held,arm,name) for name in ("hold","selected","opposite")}
               for arm in move.FACES}
    return dict(parent=sha256(raw).hexdigest(),selected_ms=selected,mujoco=parent["mujoco"],
                exposure_ms=50,lag_ms=85,policy=POLICY,selection=stats,development=records,
                held_summary=summary,held_controls=list(new.values()),held=held)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--out",type=type(OUT),default=OUT)
    args = cli.parse_args()
    data = study()
    if args.save:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    check(data==json.loads(args.out.read_bytes()),"duration mismatch")
    for key in ("selection","held_summary"):
        for arm,summary in data[key].items():
            print(key,arm,{k:[r["trial"],r["gained"],r["lost"],r["back_by_end"],r["both"],
                              r["own_retained"],r["unresolved"]] for k,r in summary.items()})
