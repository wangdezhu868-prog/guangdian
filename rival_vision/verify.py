"""Isolated pixel -> two detectors -> control dry run. No hardware access."""
from time import perf_counter
import json
import cv2
import numpy as np
from .pipeline import CameraStack
from .scenes import scene
from hardware_v3.rival.rig import ideal_calibrations
from strategy_v2.gain_live import GainLivePolicy
from strategy_v2.flow_stream import SensorLoop


def demo():
    cv2.setNumThreads(1)
    config=ideal_calibrations(plane_z_mm=17.,max_depth_mm=1100.)
    for v in config.values():v["pixels_per_mm"]=.5
    stack=CameraStack({k:config[k] for k in ("front","rear")})
    results=[]
    inference=[]
    policy_ticks=[]
    for team in ("red","white"):
        pose=(450.,1000.,0.) if team=="red" else (2550.,1000.,180.)
        pose_at=lambda t:pose
        for profile,gold in (("read",False),("gain",False),("strike",False),("read",True)):
            policy=GainLivePolicy(team,profile=profile)
            loop=SensorLoop(policy)
            loop.reset(golden=gold)
            stack.reset()
            used,published,raw,unknown,errors=0,0,0,0,[]
            for j in range(18):
                t=(0. if gold else 19.5)+j*.15
                x,y=710.-j*6.,-130.+j*10.
                front,_=scene(726161,target=True,pose=(x,y,.13))
                rear,_=scene(726166,target=False,pose=(310.,0.,0.))
                tic=perf_counter()
                batch=stack.infer({"front":(t,front),"rear":(t,rear)},pose_at)
                if j>1:inference.append((perf_counter()-tic)*1000.)
                assert batch is not None and set(batch[1]["views"])=={"front","rear"}
                raw+=len(batch[2])
                unknown+=len(batch[1]["pieces"])
                # Virtual clock. Deadline measurements are reported separately.
                now=t+.075
                loop.pose(t,pose[:2])
                fix=stack.publish(loop,batch,pose_at,now)
                if fix is not None:
                    published+=1
                    truth=np.array(pose[:2])+(1 if team=="red" else -1)*np.array([116+x,y])
                    errors.append(float(np.linalg.norm(truth-fix.xy)))
                tic=perf_counter()
                cmd=loop.tick(now)
                if j>1:policy_ticks.append((perf_counter()-tic)*1000.)
                if cmd["action"]!="stop":
                    used+=1
                    if not gold:
                        assert len(cmd["relative_points_4_8s"])==6
                        assert cmd["profile"]==profile
            assert published>0 and used>0,(team,profile,gold,raw,published,used,stack.tracker.rejected)
            assert loop.tick(now+.7)["action"]=="stop"
            stack.reset()
            loop.reset(golden=gold)
            assert stack.publish(loop,batch,pose_at,now) is None and not loop.data
            results.append(dict(team=team,policy=profile,golden=gold,frames=j+1,
                                rival_detections=raw,fixes=published,commands=used,
                                center_error_mm=round(float(np.median(errors)),2),
                                chess_outputs_not_scored=unknown))
    return dict(runs=results,clock="virtual, 75ms nominal delay per exposure",
                two_camera_ms=np.percentile(inference,[50,95,99]).round(2).tolist(),
                policy_ms=np.percentile(policy_ticks,[50,95,99]).round(2).tolist())


if __name__=="__main__":
    print(json.dumps(demo(),allow_nan=False))
