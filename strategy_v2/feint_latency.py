"""Bench the released image and controller path. Repeated still image, synthetic clocks."""
import argparse
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import json


def bench(root):
    from vision.detect import read_json,read_image,Calibration
    from strategy_v2.flow_stream import SensorLoop
    from strategy_v2.feint_live import FeintLivePolicy
    from vision_net.infer import load_detector
    detector=load_detector(model=root/"vision_net/xiangqi11n.pt",device="cuda")
    bot=FeintLivePolicy("red",profile="read",
         regular_model=root/"models/psro_br_2.onnx",golden_model=root/"models/ppo_generalist.onnx",
         flow_model=root/"models/flow.onnx")
    loop=SensorLoop(bot)
    picture=read_image(root/"vision/example/camera.png")
    calibration=Calibration(read_json(root/"vision/example/calibration.json"))
    img,control,both=[],[],[]
    stages=set()
    for i in range(220):
        t=i*.15
        start=perf_counter()
        packet=detector.detect(picture,calibration)
        loop.camera(t,packet)
        loop.pose(t,(365.,1000.))
        loop.radar(t,(2400.,840.))
        middle=perf_counter()
        cmd=loop.tick(t)
        stop=perf_counter()
        stages.add(cmd.get("stage"))
        if i==0:
            cold=1000*(stop-start)
        if i>=20:
            img.append(1000*(middle-start))
            control.append(1000*(stop-middle))
            both.append(1000*(stop-start))
        assert cmd["action"]!="stop" and len(packet["pieces"])==32
    def stats(x):
        return dict(zip(("p50","p95","p99","max"),np.round(np.percentile(x,[50,95,99,100]),3).tolist()))
    return dict(cold_ms=round(cold,2),warmup=20,n=len(both),stages=sorted(stages),image_to_packet_ms=stats(img),packet_to_command_ms=stats(control),
                serial_ms=stats(both),over_150ms=sum(x>150. for x in both),detector=detector.device,policy="ONNX CPU")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(__file__).parent/"results"/"feint")
    root=p.parse_args().root
    with TemporaryDirectory() as path, ZipFile(root/"feint_lab.zip") as z:
        z.extractall(path)
        result=bench(Path(path))
    (root/"latency.json").write_text(json.dumps(result,indent=2),"utf8")
    print(result)
