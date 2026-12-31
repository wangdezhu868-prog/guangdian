import json, pathlib
from rival_vision import crossing as c, infer
import numpy as np
import onnxruntime as ort
print("ORT",ort.__version__,ort.get_available_providers())
root=pathlib.Path("rival_vision/results/cross_drive/matches")
det=infer.GroundDetector(threads=1)
for lane in ("free","stand","rolling"):
 d=json.loads((root/(lane+"_return_native.json")).read_bytes())
 print(lane,[f["rival_count"] for f in d["frame_trace"][::2]])
 for s in d["moving_samples"]:
    if not s["exposure"]:continue
    t=(s["exposure"]["sensor_ns"]-10**9)*1e-9
    x,y=c.path("return",475,t)
    u,v=s["exposure"]["odom_mm"]
    im,tag=c.scene(726161,target=True,pose=(x-u-116,y-v,0.))
    a=det.detect(im,"front",t)
    print(round(t*1000),round(u),round(v),int(tag[0]),np.round(tag[3:7],1),round(a[0]["confidence"],2) if a else '-')
 print('confirm',[round(1000*r['observation']['fix']['time_s']) for r in d["rows"] if r.get('observation') and r['observation'].get('fix')])
