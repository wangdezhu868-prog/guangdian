"""Direct transfer test of Vincentzyx/VinXiangQi v1.4.0, released small ONNX."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vision.detect import Calibration, read_image, read_json


def run():
    path=HERE/"vin-small.onnx"
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    labels=ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    def boxes(image,threshold):
        h,w=image.shape[:2]
        gain=640/max(h,w)
        sh,sw=round(h*gain),round(w*gain)
        top,left=(640-sh)//2,(640-sw)//2
        frame=np.full((640,640,3),114,np.uint8)
        frame[top:top+sh,left:left+sw]=cv2.resize(image,(sw,sh))
        pred=session.run(None,{"images":cv2.dnn.blobFromImage(frame,1/255,swapRB=True)})[0][0]
        cls=pred[:,5:].argmax(axis=1)
        scores=pred[:,4]*pred[np.arange(len(pred)),5+cls]
        keep=(scores>=threshold)&(cls!=labels.index("board"))
        rects=pred[keep,:4].copy()
        cls,scores=cls[keep],scores[keep]
        rects[:,:2]-=rects[:,2:]/2
        keep=cv2.dnn.NMSBoxes(rects.tolist(),scores.tolist(),threshold,.5)
        return [((rects[i,:2]+rects[i,2:]/2-[left,top])/gain,labels[cls[i]]) for i in np.asarray(keep,dtype=int).ravel()]
    sample=HERE.parent/"vision"/"example"
    cal=Calibration(read_json(sample/"calibration.json"))
    truth=read_json(sample/"truth.json")["pieces"]
    img=cal.rectify(read_image(sample/"camera.png"))
    control=read_image(HERE/"upstream-example.png")
    kinds=dict(jiang="king",che="rook",ma="horse",pao="cannon",xiang="elephant",shi="advisor",bing="pawn")
    report={"release":"https://github.com/Vincentzyx/VinXiangQi/releases/tag/v1.4.0",
            "bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "destination":"held-out-font synthetic scattered board, seed 413", "truth_count":len(truth), "tests":[]}
    for threshold in (.7,.25):
        detects=boxes(img,threshold)
        matched, correct = 0,0
        if detects:
            x=np.asarray([cal.to_field(p,None) for p,_ in detects])
            y=np.asarray([[v["x"],v["y"]] for v in truth])
            dist=np.linalg.norm(x[:,None]-y[None,:],axis=2)
            a,b=linear_sum_assignment(np.where(dist<=20,dist,1e6))
            for i,j in zip(a,b):
                if dist[i,j]<=20:
                    matched+=1
                    side,kind=detects[i][1].split("_")
                    correct+=int(kinds[kind]==truth[j]["kind"] and ("red" if side=="r" else "white")==truth[j]["team"])
        report["tests"].append(dict(confidence=threshold, match_distance_mm=20,
                upstream_screenshot_piece_boxes=len(boxes(control,threshold)),detected=len(detects),
                matched=matched, correct_team_and_kind=correct))
    (HERE/"transfer.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
