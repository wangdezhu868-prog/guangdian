"""Build a standalone clock and heading-locked field inspector from checked raw decisions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from . import moving_clock as clock

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results/consumption"


def stream(report):
    frames=[]
    history=[]
    for r,s in zip(report["rows"][:-1],report["moving_samples"],strict=True):
        ex=r["policy_execution"]
        p=ex["plan"] if ex else None
        after=p["after"] if p else None
        pieces=[] if not p else [[round(x[0],1),round(x[1],1),int(x[2]),int(x[3])]
                                  for x in p["tracks"] if x[4]>=0 and x[5]>=.14]
        opp=p["opp_kin"] if p else None
        other=opp[:2] if opp and opp[0]>=0 and opp[4]<1.5 else None
        m=s["motion"]
        x,y=m["odom_mm"]
        frames.append(dict(chosen=ex["selected_skill"] if ex else None,
            skill=after["skill"] if p else None,phase=after["phase"] if p else None,
            path=after["route_mm"][after["phase"]:] if p else [],
            req=[round(1000*s["cmd"][k],2) for k in ("vx_m_s","vy_m_s")],
            pieces=pieces,rival=other,
            fix=bool(ex and r["policy_use"]["fix"] is not None)))
        for (vx,vy),(a,b,z) in zip(m["field_targets_mm_s"],m["sampled_body"],strict=True):
            history.append([round(x,3),round(y,3),round(vx,2),round(vy,2),a,-b])
            x+=vx*.01
            y+=vy*.01
        if max(abs(x-m["end_mm"][0]),abs(y-m["end_mm"][1]))>1.e-6:
            raise ValueError("viewer position mismatch")
    return dict(frames=frames,history=history)


def page(root=ROOT):
    raw=(root/"clocked.json").read_bytes()
    data=json.loads(raw)
    report=clock.audit(data)
    if dict(input_sha256=sha256(raw).hexdigest(),**report)!=json.loads(
            (root/"clocked_audit.json").read_bytes()):
        raise ValueError("changed trajectory source")
    payload={k:dict(summary=report["conditions"][k],
                    **{name:stream(r) for name,r in group.items()}) for k,group in data["raw"].items()}
    template=(HERE/"clock_view.html").read_text(encoding="utf8")
    return template.replace("/*payload*/{}",json.dumps(payload,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=page()
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        f.write(result)
