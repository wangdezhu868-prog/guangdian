"""Replay synthetic exposures through the observer that accepts live front/rear callbacks."""
from argparse import ArgumentParser
from hashlib import sha256
import json

from hardware_v3.stop.log import check
from . import cross_probe as p, cross_probe_run as runs
from .front_shadow import FrontShadow
from .paired_fix import fingerprint

MS=p.m.MS


def compare(root,z,*,automatic=True):
    """The pose history generates input frames. No archived detection or request is injected."""
    world,vehicle,_=p.replay(z)
    clock=[p.m.BEGIN]
    live=FrontShadow(*world.rig,root,team="red",golden=True,timed_gold=True,trace_plan=True,
        pair_offset_ms=50 if automatic else None,synthetic_clock=lambda:clock[0])
    live.car.sprint.skills=p.m.PushSkillLibraryCPU(0)
    check(p.ARMS[z["arm"]][0]==2,"requires intermediate front captures")
    def when(ms):
        return p.m.BEGIN+MS*ms
    def advance(ms):
        check(when(ms)>=clock[0],"clock reversal")
        clock[0]=when(ms)
    def pose(t):
        check(live.pose(when(t),*vehicle.history[t//5],0.),"pose rejected")
    def image(t,cam,extra):
        bgr=world.frames(vehicle.history[t//5],t/1000)[cam]
        event=dict(sensor_ns=when(t),received_ns=when(t+5),copied_ns=when(t+10),camera=cam)
        ok=(live.front if extra and not automatic else live.image)(event,live.profiles[cam],bgr)
        check(ok==(not extra or cam=="front"),"incorrect frame routing")
        return sha256(bgr.tobytes()).hexdigest()
    infer=live.stack.infer
    def paired(*args,**kw):
        batch=infer(*args,**kw)
        clock[0]+=75*MS
        return batch
    def run():
        live.begin()
        j=0
        for tick,sample in enumerate(z["moving_samples"]):
            base=tick*150
            # A 100 ms frame may have been copied during the previous
            # paired inference. It stays pending until after the decision.
            upcoming=sample["exposure"] is not None
            if tick and upcoming:
                pose(base-50)
                check(image(base-50,"front",True)==z["extra"][j]["image"],"buffered frame")
                if automatic:
                    image(base-50,"rear",True)
            advance(base)
            pose(base)
            check(live.poll(),"skipped decision")
            if not upcoming:
                break
            if tick:
                for stagger in (5,25):
                    if stagger==25:
                        advance(base+10)
                        check(image(base,"front",True)==z["extra"][j]["image"],"new front frame")
                        if automatic:
                            image(base,"rear",True)
                    advance(base+stagger)
                    before=live.mail
                    check(live.process() and live.mail is before,"unpaired publication")
                    record=live.front_events[-1]
                    expected=z["extra"][j]
                    check(record["outcome"]=="updated" and not record["published"] and
                          record["sensor_ns"]-p.m.BEGIN==expected["sensor_ns"] and
                          record["done_ns"]-p.m.BEGIN==expected["ready_ns"] and
                          record["pose"]==expected["pose"] and record["state"]==expected["state"] and
                          record["internal_fix"]==expected["internal_fix"],"live tracker differs")
                    j+=1
            advance(base+50)
            pose(base+50)
            advance(base+60)
            for cam in ("front","rear"):
                check(image(base+50,cam,False)==sample["exposure"]["image_sha256"][cam],"main image drift")
            check(live.process(),"lost camera pair")
        check(j==len(z["extra"]),"lost intermediate frames")
        advance((len(vehicle.history)-1)*5)
        return live.finish()
    with p.m.override(live.stack,"infer",paired):
        out=p.m.commit_trace.record(live.car,run)
    for k in ("rows","commit_heads","windows","fixes","sent_frames"):
        check(fingerprint(out[k])==fingerprint(z[k]),"live difference "+k)
    return dict(decisions=len(out["rows"])-1,fixes=out["fixes"],extra=len(out["front_shadow"]["events"]),
                pairs=out["counters"]["processed"],row_hash=fingerprint(out["rows"]),
                head_hash=fingerprint(out["commit_heads"]))


def report():
    src=p.ROOT/"matches"
    keys=[k for k in runs.design() if k[3]=="watch"]
    meta=json.loads((src/"finished.json").read_bytes())
    rows={}
    with p.c.closed_loop.models() as root:
        for k in keys:
            name=runs.key(k)
            path=src/(name+".json.gz")
            check(runs.digest(path)==meta["files"][path.name],"changed source")
            z=runs.unpack(path)
            rows[name]=compare(root,z)
            if k[:2]==runs.ORIGINAL:
                check(compare(root,z,automatic=False)==rows[name],"manual split differs")
            print(name,rows[name]["fixes"],flush=True)
    return dict(source="synthetic",sent_frames=0,main="automatic",explicit_checks=2,
                totals={k:sum(v[k] for v in rows.values()) for k in ("pairs","decisions","extra","fixes")},
                rows=rows)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=report()
    path=p.ROOT/"bridge.json"
    if args.save:
        p.c.write(path,result,False)
    check(result==json.loads(path.read_bytes()),"record changed")
    print(result["totals"])
