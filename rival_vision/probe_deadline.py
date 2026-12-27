"""Earlier no-fix deadlines under identical front-camera cadence, compared with 600 ms."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from pathlib import Path
import gzip
import json

from hardware_v3.stop.log import check
from . import cross_probe as p, cross_probe_run as runs, cross_probe_score as score

CUTS=(300,450)
DEST=p.ROOT/"deadlines"


@contextmanager
def earlier(limit):
    """Experiment-local injection. Only advance the first blind stop, never the expiry of a fix."""
    check(limit in CUTS,"unexpected deadline")
    parent=p.Brake
    class Earlier(parent):
        def decide(self,now,row,cmd,state,rear):
            new,event=super().decide(now,row,cmd,state,rear)
            if self.last is None and now>=limit:
                event["action"]="no_fix"
                new=dict(action="stop",vx_m_s=0.,vy_m_s=0.)
            return new,event
    with p.m.override(p,"Brake",Earlier):
        yield


def design():
    return [k for k in runs.design() if k[3]=="watch"]


def read(path):
    return json.loads(path.read_bytes())


def config():
    return dict(source=runs.digest(p.ROOT/"matches/finished.json"),score=runs.digest(p.ROOT/"score.json"),
                cuts=list(CUTS),variants=[runs.key(k) for k in design()],
                experiment=runs.digest(Path(__file__)),inputs=runs.protocol()["sha256"])


def run(generate=False,resume=False):
    check(not resume or generate,"resume during capture only")
    check(config()["inputs"]==read(p.ROOT/"matches/finished.json")["sha256"],"changed simulator")
    result=read(p.ROOT/"score.json")
    meta=config()
    index=DEST/"summary.json"
    if generate and not resume:
        check(not DEST.exists(),"use a fresh directory")
        p.c.write(DEST/"protocol.json",meta,False)
    check(read(DEST/"protocol.json")==meta and (not generate or not index.exists()),"protocol or path")
    data={}
    with p.c.closed_loop.models() if generate else nullcontext(None) as root:
        for i,k in enumerate(design()):
            name=runs.key(k)
            baseline=runs.unpack(p.ROOT/"matches"/(name+".json.gz"))
            line=data[name]={"600":result["table"][name]}
            for cut in CUTS:
                dest=DEST/f"{cut}_{name}.json.gz"
                with earlier(cut):
                    if generate and not dest.exists():
                        runs.resources()
                        obj=p.record(root,*k)
                        raw=json.dumps(dict(obj,deadline=cut),separators=(",",":"),allow_nan=False)
                        z=json.loads(raw)
                        case=score.measure(z,pixels=True)
                        score.compare(baseline,z,cut//150)
                        with dest.open("xb") as out:
                            out.write(gzip.compress(raw.encode(),compresslevel=5,mtime=0))
                    else:
                        z=runs.unpack(dest)
                        case=score.measure(z)
                        score.compare(baseline,z,cut//150)
                    runs.identity(z,k,baseline["weights"])
                    check(z["deadline"]==cut,"changed deadline")
                    case["sha256"]=runs.digest(dest)
                    line[str(cut)]=case
            if generate:
                print(i+1,name,[line[str(t)]["buffer_mm"] for t in (*CUTS,600)],flush=True)
    totals={}
    for group,keys in (("new",[k for k in design() if k[:2] in runs.NEW and k[4]=="fixed"]),
                       ("weak",[k for k in design() if k[4]=="weak"]),
                       ("empty",[k for k in design() if k[2]=="absent"])):
        totals[group]={str(t):score.summarize([data[runs.key(k)][str(t)] for k in keys])
                       for t in (*CUTS,600)}
    report=dict(protocol=meta,sent_frames=0,totals=totals,table=data)
    if generate:
        p.c.write(index,report,False)
    check(read(index)==report,"different deadline outcomes")
    return report


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--generate",action="store_true")
    cli.add_argument("--resume",action="store_true")
    result=run(**vars(cli.parse_args()))
    print(result["totals"]["new"])
