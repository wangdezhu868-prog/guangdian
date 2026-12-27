"""Observed timing, historical detours and restart candidates on previously held pairs."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from . import lane_scan, lane_pulse, lane_shadow, phase_run as run

check = lane_scan.check
OUT = run.ROOT/"holdout.json"


def study():
    raw = (run.ROOT/"score.json").read_bytes()
    score = json.loads(raw)
    manifest = run.ROOT/"matches"/"protocol.json"
    protocol = json.loads(manifest.read_bytes())
    check(score["protocol"]==lane_scan.digest(manifest) and protocol==run.spec()
          and set(score["files"])==set(score["table"])==set(protocol["cases"])
          and len(score["table"])==424 and score["sent_frames"]==0,"invalid plan")
    check(run.summaries(score["table"])==score["totals"],"changed summaries")
    rows = {}
    for group,k,clock,mode in run.design():
        name = run.title(k,clock,mode)
        path = manifest.parent/(name+".json.gz")
        check(lane_scan.digest(path)==score["files"][name],"changed file "+name)
        if group=="pair":
            continue
        z = run.runs.unpack(path)
        check(list(k)==z["key"] and z["mode"]==mode and z["clock"]==clock,"case mismatch")
        r = score["table"][name]
        observed = lane_shadow.analyze(z)
        proposals = lane_pulse.variant_choices(z)
        rows[name] = dict(group=group,arm=k[2],seed=k[0],clock=clock,mode=mode,
                          clear=r["clear"],contact=r["contact"],reason=r["reason"],
                          margin=r["margin"],room=bool(r["room"]),progress=r["progress"],
                          fixes=len(r["fixes"]) if isinstance(r["fixes"],(list,dict)) else r["fixes"],
                          history=sum(h["historical"] for h in r["history"].values()),
                          evidence=observed["counts"],cues={key:v["now"] for key,v in proposals.items()})
    check(len(rows)==200,"held or empty records missing")
    summary = {}
    for arm in ("continue","return","absent"):
        for clock in (("nominal",) if arm=="absent" else ("nominal","dispatch")):
            section = summary[clock+"_"+arm] = {}
            for mode in ("watch","brake","zone","host"):
                sample = [v for v in rows.values() if (v["mode"],v["arm"],v["clock"])==(mode,arm,clock)]
                check(len(sample)==(2 if arm=="absent" else 12),"unpaired")
                section[mode] = dict(n=len(sample),clear=sum(r["clear"] for r in sample),
                    contact=sum(r["contact"] for r in sample),retreat=sum(r["room"] for r in sample),
                    history=sum(r["history"] for r in sample),fix=sum(bool(r["fixes"]) for r in sample),
                    reasons=dict(Counter(r["reason"] for r in sample)),
                    evidence={k:sum(r["evidence"].get(k,0) for r in sample) for k in ("observed","missing","pending")},
                    triggers={k:sum(k in r["cues"] for r in sample) for k in lane_pulse.VARIANTS})
    return dict(source=sha256(raw).hexdigest(),sent_frames=0,summary=summary,rows=rows)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    data = study()
    lane_scan.verify(data,OUT,args.save)
    for key,section in data["summary"].items():
        print(key,[(k,v["clear"],v["contact"],v["retreat"],v["fix"],v["history"],
                    list(v["triggers"].values())) for k,v in section.items()])
