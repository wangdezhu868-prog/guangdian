import json,cv2
from .layout import ROOT,anchors,SETS

def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)

def codes():
    return {str(i):cv2.aruco.generateImageMarker(dictionary(),i,6).tolist()
            for k in SETS for i in anchors(k)}

if __name__=="__main__":
    (ROOT/"codes.json").write_text(json.dumps(codes(),separators=(",",":"))+"\n",encoding="utf8")
