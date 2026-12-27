"""Replay full image callbacks and prove the new shadow tap is observational."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import edge_loop as e, probe_bridge
from .edge_shadow import EdgeShadow
from .edge_view import VisibleBox
from .edge_score import verified

p,q,runs = e.p,e.q,e.runs


def compare(root,net,z,k):
    output = []
    class Replay(EdgeShadow):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,visible=net,**kwargs)

        def process(self):
            result = super().process()
            if result:
                check(self.side_step(),"missing branch view")
            return result

        def finish(self):
            data = super().finish()
            output.append(data["edge_shadow"])
            return data

    with (e.path_context(k),e.policy.vehicle(z["evidence"],z["mode_trial"],z["surveyed"]),
          p.m.override(probe_bridge,"FrontShadow",Replay)):
        result = probe_bridge.compare(root,z)
    check(len(output)==1 and output[0]["counts"]=={"measured":len(z["evidence"])},"side event count")
    for actual,wanted in zip(output[0]["events"],z["evidence"],strict=True):
        check(all(actual[f]==wanted[f] for f in ("ms","proposal","edge","flow","lk"))
              and actual["paired"]==(wanted["ms"]%150==50),"different side evidence")
    result["edge_views"] = len(z["evidence"])
    return result


def report(folder=e.data.ROOT/"matches"):
    manifest = folder/"finished.json"
    meta,files = verified(folder)
    net = VisibleBox()
    rows = {}
    with p.c.closed_loop.models() as root,q.experiment(q.ROOT,"near"):
        for group,k in e.cases():
            if group=="new" and k[0]>8240002 or group=="empty" and k[0]>8241000:
                continue
            for mode in (("watch","room") if group=="reference" and k[2]=="return" else ("watch",)):
                gc.collect()
                runs.resources()
                f = e.name(folder,mode,k)
                check(runs.digest(f)==files[f.name],"record mismatch")
                z = runs.unpack(f)
                e.identity(z,mode,k,meta)
                rows[f.name] = compare(root,net,z,k)
                print(f.name,rows[f.name]["edge_views"],flush=True)
    counts = {key:sum(v[key] for v in rows.values()) for key in ("edge_views","pairs","extra","decisions")}
    print(counts,flush=True)
    return dict(source="synthetic",sent_frames=0,manifest=runs.digest(manifest),counts=counts,
                script=runs.digest(Path(__file__)),observer=runs.digest(Path(__file__).with_name("edge_shadow.py")),
                model=net.digest,table=rows)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?",default=e.data.ROOT/"matches")
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dest = args.folder.parent/"bridge.json"
    result = report(args.folder)
    if args.save:
        p.c.write(dest,result,False)
    check(json.loads(dest.read_bytes())==result,"observer output drift")
