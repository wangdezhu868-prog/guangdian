"""Optional asynchronous pixel-to-command adapter for the project YOLO11 detector."""
import argparse
import json
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter

from strategy_v2.flow_stream import SensorLoop, stamp
from strategy_v2.flow_live import FlowLivePolicy


class CameraWorker:
    """One detector thread and one pending image. Use a new worker per round."""
    def __init__(self, loop, detector, calibration):
        self.loop=loop
        self.detector=detector
        self.calibration=calibration
        self.cv=Condition()
        self.pending=None
        self.latest=-1.
        self.done=-1.
        self.dropped=0
        self.error=None
        self.closed=False
        self.count=0
        self.thread=Thread(target=self._run,daemon=True)
        self.thread.start()

    def submit(self, exposure_s, image_bgr, pose=None, camera_opponent_xy=None):
        ts=stamp(exposure_s)
        image=image_bgr.copy()
        with self.cv:
            if self.error:
                raise RuntimeError("Detector failed") from self.error
            if self.closed or ts<=self.latest:
                return False
            self.latest=ts
            self.dropped+=int(self.pending is not None)
            self.pending=ts,image,None if pose is None else tuple(pose),camera_opponent_xy
            self.cv.notify_all()
        return True

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.pending is not None or self.closed)
                if self.closed:
                    return
                ts,image,pose,other=self.pending
                self.pending=None
            try:
                packet=self.detector.detect(image,self.calibration,pose=pose)
                self.loop.camera(ts,packet,other)
                with self.cv:
                    self.count=len(packet["pieces"])
                    self.done=ts
                    self.cv.notify_all()
            except Exception as exc:
                with self.cv:
                    self.error=exc
                    self.closed=True
                    self.cv.notify_all()
                return

    def wait(self, exposure_s, timeout=20.):
        """For integration tests only. Do not wait on the motor control thread."""
        with self.cv:
            self.cv.wait_for(lambda:self.done>=exposure_s or self.closed,timeout=timeout)
            if self.error:
                raise RuntimeError("Detector failed") from self.error
            if self.done<exposure_s:
                raise TimeoutError("No frame available")

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        with self.cv:
            self.closed=True
            self.cv.notify_all()
        self.thread.join()


def demo(root, device):
    from vision.detect import Calibration,read_image,read_json
    from vision_net.infer import load_detector
    profile=read_json(root/"flow_profile.json")["profile"]
    loop=SensorLoop(FlowLivePolicy("red",profile=profile,regular_model=root/"models/psro_br_2.onnx",
                    golden_model=root/"models/ppo_generalist.onnx", flow_model=root/"models/flow.onnx"))
    detector=load_detector(device=device)
    image=read_image(root/"vision/example/camera.png")
    calibration=Calibration(read_json(root/"vision/example/calibration.json"))
    with CameraWorker(loop,detector,calibration) as worker:
        start=perf_counter()
        worker.submit(0.,image)
        worker.wait(0.,timeout=60.)
        first_ms=round(1000*(perf_counter()-start),2)
        # Synthetic localization and tracking for the example still image.
        loop.pose(.1,(365.,1000.))
        loop.radar(.1,(2480.,840.))
        cmd=loop.tick(.15)
        if cmd["action"]=="stop" or not worker.count:
            raise RuntimeError(cmd)
        return dict(device=detector.device, pieces=worker.count, first_image_ms=first_ms, command=cmd)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu",choices=("cuda","cpu"))
    p.add_argument("--root",type=Path,default=Path("."))
    a=p.parse_args()
    print(json.dumps(demo(a.root,a.device),ensure_ascii=False,indent=2))
