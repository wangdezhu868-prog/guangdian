"""Adapter for an existing stationary D54 + near_touch_io capture, never hardware access."""
from pathlib import Path
import argparse
import json
from hardware_v3.near_touch_io.association import Timeline,g10_rows
from hardware_v3.near_touch_io.replay import validate
from .gap import require
from .bench import frame,reference,pair,reject_duplicates,CLOCK


def convert(obj,shot,ticks,centre):
    a,b=validate(obj)
    require(obj["fixture"]=="static" and obj["source"]==shot["source"] and
            obj["run_id"]==shot["run_id"],"only a single stationary matching session is supported")
    timeline=Timeline(obj["frames"],obj["camera"]["readout_bound_ms"])
    raw={r["seq"]:r for r in obj["frames"] if r["active"]}
    pose=tuple(centre)+(90.*shot["heading_quarters"],)
    out=[]
    for tick in ticks:
        for key in ("clock","boot","run_id","source"):
            require(tick[key]==obj[key],"wrong decision clock, boot, source, or trial")
        require(tick["clock"]==CLOCK and tick["case_id"]==shot["case_id"],"wrong station")
        d=tick["decision_ns"]
        require(type(d) is int and a<=d<=b,"decision outside capture")
        view=timeline.before(d,d)
        require(view is not None,"no causally available exposure")
        image=raw[view["seq"]]
        measured=g10_rows(timeline,d,pose)
        # The G10 fixture export contains only objects in this most recent frame.
        # A carried track from another exposure must instead use the direct frame API.
        t=image["sensor_ns"]
        stamps=[t if row[4]>=0 else None for row in measured]
        for row,stamp in zip(measured,stamps):
            if stamp is not None:require(abs(row[4]-(d-stamp)*1e-9)<1e-7,"earlier exposure needs raw slot stamps")
        q=frame(run_id=shot["run_id"],source=obj["source"],case_id=shot["case_id"],side=shot["side"],
                heading_quarters=shot["heading_quarters"],tick=tick["tick"],sensor_ns=t,
                received_ns=image["received_ns"],ready_ns=image["ready_ns"],decision_ns=d,
                new_cam=not out or t!=out[-1]["sensor_ns"],car_mm=centre,tracks=measured,track_sensor_ns=stamps)
        pair(shot,q,out[-1] if out else None)
        out.append(q)
    require(out,"missing decision timestamps")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("shots","session","decisions","out"):p.add_argument(name,type=Path)
    p.add_argument("--centre",nargs=2,type=float,required=True)
    args=p.parse_args()
    obj=json.loads(args.session.read_text(encoding="utf-8-sig"),object_pairs_hook=reject_duplicates)
    decisions=[json.loads(line,object_pairs_hook=reject_duplicates)
               for line in args.decisions.read_text(encoding="utf-8-sig").splitlines()]
    shot=reference(args.shots)[obj["run_id"]]
    logs=convert(obj,shot,decisions,args.centre)
    with args.out.open("x",encoding="utf8") as f:
        for row in logs:f.write(json.dumps(row,allow_nan=False)+"\n")
    print("stationary D54 replay:",len(logs))
