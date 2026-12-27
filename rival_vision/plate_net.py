"""Net points in the red goal, reconstructing all disks at 5 ms from actual branch requests."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from hardware_v3.stop.log import check
from . import plate_loop as loop, push_follow as pf

ROOT=Path(__file__).resolve().parent/"results/plate_loop"


def tally(points,labels):
    # Count the current membership, not cumulative entries. A disk can leave the goal.
    members=[(i,pf.signed(label)) for i,((x,y),label) in enumerate(zip(points,labels,strict=True))
             if loop.sim.inside(x,y)]
    plus=sum(v for _,v in members if v>0)
    minus=-sum(v for _,v in members if v<0)
    return dict(red=plus,white=minus,net=plus-minus,members=[i for i,_ in members])


class Net(loop.Finish):
    def __init__(self,ref):
        super().__init__(ref)
        self.events=[]
        self.update(0)

    def update(self,t):
        points=self.data.qpos[4:].reshape(32,3)[:len(self.labels),:2]
        status=tally(points,self.labels)
        if not self.events or self.events[-1]["members"]!=status["members"]:
            self.events.append(dict(ms=t,**status))

    def substep(self,target,ms):
        super().substep(target,ms)
        self.update(ms+5)


def report(root=ROOT):
    folder=root/"matches"
    summary=json.loads((folder/"summary.json").read_bytes())
    cases={}
    for layout in loop.CHECK:
        cases[layout]={}
        for arm in loop.f.ARMS:
            audit=summary["results"][layout]["arms"][arm]
            raw=(folder/(layout+"_"+arm+".json")).read_bytes()
            check(sha256(raw).hexdigest()==audit["input_sha256"],"different recording")
            d=json.loads(raw)
            world=Net(d["reference"])
            for i,s in enumerate(d["record"]["moving_samples"]):
                world.advance(s["cmd"],i)
            check(world.history==d["reference"]["snapshots"] and world.history[-1]["ms"]==4050
                  and world.first==audit["first_red_ms"] and world.other==audit["first_white_ms"],
                  "goal replay does not reproduce closed loop")
            events=world.events
            cases[layout][arm]=dict(first_positive_ms=next((e["ms"] for e in events if e["net"]>0),None),
                                    min_net=min(e["net"] for e in events),max_net=max(e["net"] for e in events),
                                    final_net=events[-1]["net"],labels=world.labels,events=events)
    return dict(end_ms=4050,cases=cases)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    result=report()
    path=ROOT/"net.json"
    if parser.parse_args().save:
        loop.cv.write(path,result)
    check(json.loads(path.read_bytes())==result,"different red goal counts")
    for layout,arms in result["cases"].items():
        r=arms["stock"]
        print(layout,r["min_net"],r["first_positive_ms"],r["events"][-1])
