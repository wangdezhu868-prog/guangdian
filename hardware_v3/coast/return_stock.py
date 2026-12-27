"""Check the frozen 160 ms waypoint on unmodified simulated GMR smoothing."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import return_duration as duration

m = duration.move
check = m.check
OUT = m.ROOT/"return_stock.json"
PHASES = (5,10)


def pair(model,control,arm,due,phase):
    check(phase in PHASES,"unregistered phase")
    with patch.object(m.d,"MODE","stock"),patch.object(m.d,"PHASE",phase):
        drive = m.d.Return(arm=="release")
        check(drive.plant.mode=="stock" and drive.plant.first*m.ref.STEP==phase,
              "did not select original smoothing")
        return {key:duration.replay(model,control,arm,due,ms) for key,ms in (("hold",0),("selected",160))}


def read():
    raw = duration.OUT.read_bytes()
    parent = json.loads(raw)
    check(parent["mujoco"]==m.sim.mj.__version__ and parent["selected_ms"]==160
          and parent["parent"]==sha256(m.OUT.read_bytes()).hexdigest()
          and parent["policy"]==duration.POLICY=="one50" and m.DESIGN["one50"]==(50,85,1,0)
          and m.d.MODE=="zero" and m.d.PHASE==5,"duration, vision or model changed")
    ref = (m.ROOT/"station_probe.json").read_bytes()
    archive = (m.ROOT/"station_wait.json").read_bytes()
    check(json.loads(m.OUT.read_bytes())["station_wait_sha256"]==sha256(archive).hexdigest()
          and json.loads(archive)["source_sha256"]==sha256(ref).hexdigest(),"changed controls")
    controls = dict(development=json.loads(ref)["controls"],held=parent["held_controls"])
    return parent,controls,sha256(raw).hexdigest()


def study():
    model = m.sim.field()
    parent,controls,digest = read()
    rows,summary = {},{}
    for group,base in controls.items():
        sources = {m.ref.key(z):z for z in base}
        check(len(sources)==48 and len(parent[group])==96,"incomplete grid")
        for phase in PHASES:
            key = group+"_"+str(phase)
            group_rows = rows[key] = []
            for r in parent[group]:
                item = {k:r[k] for k in (*m.ref.clock.FIELDS,"due_ms")}
                for arm in m.FACES:
                    item[arm] = pair(model,sources[m.ref.key(item)],arm,item["due_ms"],phase)
                group_rows.append(item)
            summary[key] = {arm:{mode:duration.paired(group_rows,arm,mode)
                                for mode in ("hold","selected")} for arm in m.FACES}
            print(key,{arm:[[q["trial"],q["back_by_end"],q["both"],q["gained"],q["lost"],
                            q["own_retained"],q["unresolved"]] for q in report.values()]
                       for arm,report in summary[key].items()},flush=True)
    return dict(parent=digest,mujoco=parent["mujoco"],mode="stock",duration_ms=160,
                phases_ms=list(PHASES),summary=summary,rows=rows)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    data = study()
    if args.save:
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    check(data==json.loads(args.out.read_bytes()),"stock recheck failed")
