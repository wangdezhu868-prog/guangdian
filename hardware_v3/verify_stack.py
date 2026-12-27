"""Offline regulation + golden packet-to-command integration. No UART opens."""
import hashlib
import json
from pathlib import Path
import struct
import math
from functools import reduce
from operator import xor

from strategy_v2.mind_camera import combine
from strategy_v2.mind_live import MindLivePolicy
from strategy_v2.flow_stream import SensorLoop
from hardware_v3.electronics.chassis_link import command_frame,Stream,ZERO,from_vision


def validate():
    for line in Path("SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,k=line.split("  ",1)
        if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=h:
            raise ValueError(k)
    raw=struct.pack(">BB9hH",0x7b,0,0,0,0,0,0,0,0,0,0,11800)
    feedback=Stream().feed(raw+bytes([reduce(xor,raw),0x7d]))[0]
    pkt=json.loads(Path("vision_net/sample_plan_input.json").read_text(encoding="utf8"))
    pkt["visible_polygon_mm"]=[[0,0],[3000,0],[3000,2000],[0,2000]]
    rows=[]
    for team in ("red","white"):
        car=MindLivePolicy(team,profile="gate")
        loop=SensorLoop(car)
        heading=0. if team=="red" else math.pi
        pose=(310.,950.) if team=="red" else (2690.,950.)
        for gold in (False,True):
            loop.reset(golden=gold)
            moving=0
            for j in range(42):
                t=j*.15
                merged=combine({"front":(t,pkt),"left":(t,pkt)})
                if len(merged["pieces"])!=len(pkt["pieces"]):
                    raise ValueError("Duplicated observations")
                from_vision(loop,t,merged,pose,(2000.-j*5.,1250.))
                cmd=loop.tick(t)
                assert cmd["action"]!="stop"
                # Dummy feedback for an offline loopback test only.
                kw=dict(now=t,cmd_time=t,pose_time=t,feedback_time=t,feedback=feedback,
                        yaw_cw=heading,heading_cw=heading)
                if command_frame(cmd,**kw)[0]!=ZERO:
                    raise ValueError("Default must inhibit")
                b,why=command_frame(cmd,permit=True,stopped=False,**kw)
                if len(b)!=11 or reduce(xor,b[:9])!=b[9] or why not in ("stationary","ok"):
                    raise ValueError((why,cmd))
                moving+=int(b!=ZERO)
                # Fresh pose/feedback cannot renew an expired decision.
                kw.update(now=t+.25,pose_time=t+.25,feedback_time=t+.25)
                assert command_frame(cmd,permit=True,stopped=False,**kw)[0]==ZERO
            assert moving>0 and loop.tick(t+.8)["action"]=="stop"
            rows.append(dict(team=team,golden=gold,cycles=j+1,nonzero=moving))
    print(json.dumps(rows))


if __name__=="__main__":
    validate()
