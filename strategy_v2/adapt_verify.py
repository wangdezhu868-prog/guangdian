"""Portable end-to-end dry runs. No simulator, PyTorch, camera, network or serial device."""
import json
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.rival.rig import plane_to_pixel,from_homography
from rival_vision.near import NearStack
from rival_vision.two_views import TwoViewGlyph
from strategy_v2.opening_live import OpeningPolicy
from rival_vision.glyph import GlyphBatch
from strategy_v2.adapt_live import AdaptivePolicy
from strategy_v2.flow_stream import SensorLoop
from strategy_v2.g5_watch import install

def near_check():
    # Synthetic exposure pair only, never substitute these for measured intrinsics.
    p=Path(__file__).resolve().parents[1]/"rival_vision"/"results"
    study=json.loads((p/"near"/"study.json").read_text("utf8"))
    frames={}
    config={}
    for k,center,deg in (("front",(116,0,240),31.),("near",(137,47,240),54.)):
        im=cv2.imdecode(np.fromfile(p/"near"/(k+".png"),np.uint8),cv2.IMREAD_COLOR)
        h=plane_to_pixel("front",640,360,centers={"front":center},pitch_deg=deg,plane_z_mm=17.)
        points=cv2.perspectiveTransform(np.float64([study["windows"][k]]),h)[0]
        config[k]=from_homography(h,[640,360],points,17.)
        frames[k]=(1.,im)
    stack=NearStack(config,glyph=GlyphBatch(p/"glyph2"/"glyph.onnx"))
    pose=lambda t:(800.,1000.,0.)
    together=stack.infer_golden(frames,pose)
    assert set(together[3])=={"front","near"}
    assert all(item["camera"]!="near" for item in together[2])
    both=TwoViewGlyph(config,glyph=stack.glyph,chess=stack.chess,detector=stack.detector)
    checked=both.infer_golden(frames,pose)
    assert checked[2:]==together[2:] and len(checked[1]["pieces"])>=5
    frames["near"]=(1.008,frames["near"][1])
    later=stack.infer_golden(frames,pose)
    assert list(later[3])==["front"] and later[1]["time_s"]==1.
    assert len(together[1]["pieces"])>=5
    assert stack.infer_golden({"near":frames["near"]},pose) is None
    return dict(components=len(together[1]["pieces"]),both=len(checked[1]["pieces"]),later_group=later[1]["views"])

def smoke():
    root=Path(__file__).resolve().parents[1]
    models=root/"models"
    if (models/"adapt.onnx").is_file():
        return exercise(models,models/"adapt.onnx")
    # The training project keeps the frozen portable base as a checked archive.
    from tempfile import TemporaryDirectory
    from hashlib import sha256
    from zipfile import ZipFile
    out=root/"strategy_v2"/"results"
    old=out/"gain"/"mini_mec_vision_lab.zip"
    info=json.loads(old.with_name("bundle.json").read_text("utf8"))
    if sha256(old.read_bytes()).hexdigest()!=info["sha256"]:
        raise ValueError("base archive mismatch")
    with TemporaryDirectory() as td,ZipFile(old) as z:
        base=Path(td)
        (base/"balance.json").write_bytes(z.read("models/balance.json"))
        for name in ("flow","gain","opponent","goal","psro_br_2","ppo_generalist"):
            (base/(name+".onnx")).write_bytes(z.read("models/"+name+".onnx"))
        return exercise(base,out/"adapt"/"model"/"adapt.onnx")

def exercise(models,adapt):
    cv2.setNumThreads(1)
    paths=dict(regular_model=models/"psro_br_2.onnx",golden_model=models/"ppo_generalist.onnx",
               flow_model=models/"flow.onnx",opponent_model=models/"opponent.onnx",
               gain_model=models/"gain.onnx",adapt_model=adapt)
    result={"optics":near_check(),"cases":[]}
    for team in ("red","white"):
        sign=1 if team=="red" else -1
        for profile in ("read","gain","switch","react"):
            car=OpeningPolicy(team,**paths) if profile=="read" else AdaptivePolicy(team,profile=profile,**paths)
            loop=SensorLoop(car)
            watch=install(car)
            packet=dict(units="mm",frame="field",
                        pieces=[dict(x=1500.-sign*230.,y=1050.,team=team,value=3)])
            for i in range(150):
                t=i*.15
                loop.pose(t,(1500.-sign*620.,1040.))
                loop.camera(t,packet)
                loop.radar(t,(1500.+sign*(850.-max(0,i-139)*43.),1030.),(0.,0.))
                cmd=loop.tick(t+.045)
                assert len(cmd["forecast_direction"])==3 and len(cmd["change_vs_base_3s"])==5
                for key in ("draw","recall"):
                    joint=cmd["response_table_3s"][key]
                    assert abs(sum(joint.values())-1.)<1.e-6
                    assert abs(joint["base_only"]+joint["both"]-cmd[key+"_3s"]["base"])<1.e-6
                    assert abs(joint["action_only"]+joint["both"]-cmd[key+"_3s"]["action"])<1.e-6
                assert cmd["profile"]==profile and abs(sum(cmd["reference_behavior"].values())-1.)<1e-5
            assert abs(car.hx).max()>0
            assert loop.tick(t+.55)["action"]=="stop"
            loop.reset(golden=True)
            assert not car.hx.any() and not car.gate.any() and car.style is None
            for i in range(43):
                t=i*.15
                loop.pose(t,(1500.+sign*(-1000.+40*min(i,32)),1000.+sign*180.))
                loop.camera(t,packet)
                loop.tick(t)
            assert set(watch.history)=={"5.10","6.00"},watch.error
            result["cases"].append(dict(team=team,profile=profile,regular_ticks=150,gold_ticks=43,
                         last_expert=cmd["last_expert"],alerts=len(watch.history)))
    return result

if __name__=="__main__":print(json.dumps(smoke(),allow_nan=False))
