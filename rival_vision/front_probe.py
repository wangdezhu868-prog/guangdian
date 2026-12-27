"""Optional front-only tracking between paired views. No policy, chess or serial access."""
from hashlib import sha256
import math

import cv2
import numpy as np

from hardware_v3.stop.log import check
from hardware_v3.field.session import STALE_NS


def history(tracker):
    return dict(hits=tracker.hits,last_ns=round(tracker.last*1e9),
                rejected={k:int(v) for k,v in sorted(tracker.rejected.items()) if v})


class FrontProbe:
    """Call only on the existing single producer, in capture order before the next pair.

    Times are seconds since the round began. Never publish the result of an
    unpaired view. Repeated calls cannot turn one exposure into two hits.
    """
    def __init__(self,stack,maps):
        self.stack=stack
        self.generation=stack.generation
        self.maps=maps["front"]
        self.last=-1.

    def consume(self,bgr,exposure,ready,pose_at):
        tracker=self.stack.tracker
        check(self.generation==self.stack.generation,"camera stack reset")
        check(math.isfinite(exposure) and math.isfinite(ready) and
              0<=exposure<=ready and round((ready-exposure)*1e9)<STALE_NS and
              ready-exposure<tracker.max_age,"expired front exposure")
        check(exposure>max(self.last,tracker.last_packet,tracker.last) and ready>=tracker.now,
              "nonmonotone front update")
        pose=pose_at(exposure)
        check(pose is not None and len(pose)==3 and np.isfinite(pose).all() and
              0<=pose[0]<=3000 and 0<=pose[1]<=2000,"missing exposure pose")
        check(bgr.dtype==np.uint8 and bgr.shape==(*self.maps[0].shape[:2],3),"wrong front image")
        pixels=cv2.remap(bgr,*self.maps,cv2.INTER_LINEAR)
        rows=self.stack.detector.detect(pixels,"front",exposure)
        check(all(r["camera"]=="front" and r["time_s"]==exposure for r in rows),"unexpected front time")
        before=tracker.last_packet
        internal=tracker.update(rows,pose_at,ready)
        check(tracker.last_packet==before,"front-only update published")
        self.last=exposure
        return dict(sensor_ns=round(exposure*1e9),ready_ns=round(ready*1e9),pose=list(pose),
                    image=sha256(bgr.tobytes()).hexdigest(),rectified=sha256(pixels.tobytes()).hexdigest(),
                    detections=rows,state=history(tracker),internal_fix=internal is not None)


def offsets(rate,base):
    """Milliseconds. 50 ms after each decision belongs to the unchanged paired stream."""
    check(type(base)==int and base>=0 and base%150==0 and rate in (0,1,2),"bad front schedule")
    if not base:
        return ()
    return ((base-50,base+5),(base,base+25))[2-rate:]
