"""Read-only G11 camera adviser for G17. Reuses old weight bytes and exact selection code."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from strategy_v2.g15_live import Camera,window,WEIGHTS

OUT=Path(__file__).resolve().parent/"results"/"g17"


class Vision:
    """One adviser per robot. No actuator access, strategy fitting or physical-state labels."""
    def __init__(self,folder=OUT):
        root=Path(folder)
        weights=json.loads((root/"plan.json").read_text("utf8"))["weighted"]
        for f in WEIGHTS:
            if sha256((root.parent/f).read_bytes()).hexdigest()!=weights[f]:
                raise ValueError("Changed G11 model "+f)
        self.cam=Camera(root.parent)
        self.reset()

    def reset(self):
        self.next_tick=20
        self.side=None

    def advise(self,t,local,tracks,cmd,side,state,*,active=True):
        """Query on pre-command data. cmd covers t-5 to t-1, state is the six-value planner tuple."""
        if t!=self.next_tick or t not in (20,24) or self.side not in (None,side):
            raise ValueError("Wrong stage or side; call reset before a new game")
        self.next_tick=None
        if not active:
            return None
        hist=window(t,local,tracks,cmd,side)[None]
        tr=np.asarray(tracks,dtype=np.float32)[-1:]
        x,on,fast=self.cam.features(t,hist,tr,np.asarray(state,np.float32)[None],np.array([side]),np.ones(1,bool))
        self.side=side
        if t==20 and not on[0]:
            self.next_tick=24
        return dict(tick=t,skill=int(fast[0]) if on[0] else None,next_tick=self.next_tick,score=float(x[0,-1]))
