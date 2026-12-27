"""Two independent detectors on rectified BGR frames. No hardware writes."""
import math
import numpy as np
from vision.detect import Calibration
from vision_net.infer import YoloDetector
from strategy_v2.mind_camera import combine
from hardware_v3.rival.tracker import RivalTracker
from .infer import GroundDetector


class CameraStack:
    """The pose source must bracket each exposure. Threading belongs to the caller.

    'infer' may run on the producer thread. The same producer should call 'publish'
    with a new timestamp when inference completes. Control calls SensorLoop.tick
    independently. reset() the stack and loop together between rounds.
    """
    def __init__(self,calibrations,*,centers=None,detector=None,chess=None,sigma_accel=4500.):
        if any(c.get("plane_z_mm",17.)!=17. for c in calibrations.values()):
            raise ValueError("chess and tracker share a chess-top z=17 mm calibration")
        self.maps={key:Calibration(c) for key,c in calibrations.items()}
        self.detector=GroundDetector() if detector is None else detector
        self.chess=YoloDetector(threads=2) if chess is None else chess
        self.tracker=RivalTracker(calibrations,centers=centers,
                                  min_score=self.detector.threshold,sigma_accel=sigma_accel)
        self.reset()

    def reset(self):
        self.tracker.reset()
        self.generation=getattr(self,"generation",0)+1

    def _view(self,name,t,im,pose):
        return name,t,self.chess.detect(im,self.maps[name],pose),self.detector.detect(im,name,t)

    def infer(self,frames,pose_at,*,pool=None):
        """Use a caller-owned ThreadPoolExecutor for concurrent views if supplied."""
        generation=self.generation
        if not frames or not set(frames)<=set(self.maps):
            raise ValueError("need known camera names and exposures")
        if not all(math.isfinite(t) and t>=0 for t,_ in frames.values()):
            raise ValueError("invalid exposure")
        latest=max(t for t,_ in frames.values())
        views,rows,times={},[],{}
        jobs=[]
        for name,(t,im) in frames.items():
            if latest-t>self.tracker.skew+1e-9:continue
            pose=pose_at(t)
            if pose is None:continue
            if len(pose)!=3 or not np.isfinite(pose).all() or not(0<=pose[0]<=3000 and 0<=pose[1]<=2000):
                continue
            jobs.append((name,t,im,tuple(pose)))
        if pool is None:
            output=[self._view(*j) for j in jobs]
        else:
            running=[pool.submit(self._view,*j) for j in jobs]
            output=[f.result() for f in running]
        for name,t,packet,dets in output:
            views[name]=(t,packet)
            rows.extend(dets)
            times[name]=t
        if not views:return None
        return generation,combine(views,skew=self.tracker.skew),rows,times

    def publish(self,loop,batch,pose_at,now):
        if batch is None or batch[0]!=self.generation:
            return None
        _,packet,rows,times=batch
        return self.tracker.ingest(loop,rows,pose_at,now,packet,view_times=times)
